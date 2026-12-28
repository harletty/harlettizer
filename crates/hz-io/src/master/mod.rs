//! The master file set: a config, an event stream, and an audio component.

mod config;
mod metadata;

pub use config::{
    BedInstance, Channel, Config, DownmixMode, Fps, Object, Presentation, PresentationType,
    SourceCodec, TrimMode, TrimOptions, WarpMode,
};
pub use metadata::{Event, EventStream, Zones, screen_codes};

use hz_core::{Error, Result};

/// The master-format version this crate writes.
///
/// Every master seen carries this, and a set written with a version nothing
/// recognises is a set nothing will open.
pub const DAMF_VERSION: &str = "0.5.1";
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// A master set on disk: the config, plus where its components actually are.
#[derive(Debug, Clone)]
pub struct MasterSet {
    pub config_path: PathBuf,
    pub config: Config,
    /// One entry per presentation, in the config's order.
    pub components: Vec<Components>,
}

/// Where one presentation's components resolved to.
#[derive(Debug, Clone)]
pub struct Components {
    pub metadata: Component,
    pub audio: Component,
}

/// The outcome of resolving one component reference.
///
/// A third of the masters seen name components that are not what is on disk
/// — a stale name left by an earlier rescan. Resolving by convention rescues
/// them, and keeping the distinction in the type means a caller can report it
/// instead of discovering it later.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Component {
    /// The config's name exists.
    Exact(PathBuf),
    /// The config's name is stale; the file named after the config exists.
    ByConvention { referenced: String, path: PathBuf },
    /// Neither name exists.
    Missing { referenced: String },
}

impl Component {
    /// The file to actually read, if there is one.
    pub fn path(&self) -> Option<&Path> {
        match self {
            Self::Exact(path) | Self::ByConvention { path, .. } => Some(path),
            Self::Missing { .. } => None,
        }
    }

    pub fn is_present(&self) -> bool {
        self.path().is_some()
    }

    /// Whether the config's own name for this component was wrong.
    pub fn is_stale(&self) -> bool {
        matches!(self, Self::ByConvention { .. })
    }

    fn resolve(dir: &Path, stem: &str, suffix: &str, referenced: &str) -> Self {
        let named = dir.join(referenced);
        if named.is_file() {
            return Self::Exact(named);
        }
        let conventional = dir.join(format!("{stem}.{suffix}"));
        if conventional.is_file() {
            return Self::ByConvention {
                referenced: referenced.to_string(),
                path: conventional,
            };
        }
        Self::Missing {
            referenced: referenced.to_string(),
        }
    }
}

impl MasterSet {
    /// Read the config at `path` and locate the components it names.
    pub fn open(path: &Path) -> Result<Self> {
        let config = Config::read(path)?;
        let dir = path.parent().unwrap_or(Path::new("."));
        let stem = stem_of(path);

        let components = config
            .presentations
            .iter()
            .map(|p| Components {
                metadata: Component::resolve(dir, stem, "atmos.metadata", &p.metadata),
                audio: Component::resolve(dir, stem, "atmos.audio", &p.audio),
            })
            .collect();

        Ok(Self {
            config_path: path.to_path_buf(),
            config,
            components,
        })
    }

    /// Read one presentation's event stream.
    ///
    /// Refused where what it states of one of the presentation's objects is
    /// none of its kind, whatever the events are read for: a position that is
    /// not three coordinates would leave the object silent or where it was, and
    /// a value that is not a finite number is written as one that cannot be
    /// read back. A gain of `-inf` is silence. A rate of 0 Hz is refused too:
    /// no sample has a time by it. So is a bed channel of no name, here because
    /// what reads the events is what goes on to the sound.
    pub fn read_events(&self, presentation: usize) -> Result<EventStream> {
        let components = self.components.get(presentation).ok_or_else(|| {
            Error::malformed(&self.config_path, format!("no presentation {presentation}"))
        })?;

        self.config.presentations[presentation].check_bed_names(&self.config_path)?;

        match components.metadata.path() {
            Some(path) => {
                let stream = EventStream::read(path)?;
                if stream.sample_rate == Some(0) {
                    return Err(Error::malformed(path, "a sampleRate of 0 Hz"));
                }
                let objects = &self.config.presentations[presentation].objects;
                let objects: BTreeSet<u32> = objects.iter().map(|object| object.id).collect();
                // What is wrong with an event before whose it is: next to none
                // has anything to look up.
                let wrong = stream.events.iter().find_map(|event| {
                    let what = event.misstated()?;
                    let id = event.id.filter(|id| objects.contains(id))?;
                    Some((event.sample_pos.unwrap_or(0), id, what))
                });
                if let Some((sample, id, what)) = wrong {
                    return Err(Error::malformed(
                        path,
                        format!("{what} of object {id} at sample {sample}"),
                    ));
                }
                Ok(stream)
            }
            None => Err(Error::MissingComponent {
                referenced_by: self.config_path.clone(),
                reference: self.config.presentations[presentation].metadata.clone(),
            }),
        }
    }
}

/// The stem every component of a set shares: `foo.1.atmos` → `foo.1`.
fn stem_of(config_path: &Path) -> &str {
    let name = config_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    name.strip_suffix(".atmos").unwrap_or(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// Fixtures go under `target/`, never the system temp directory.
    fn fixture_dir(name: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-fixtures/hz-io")
            .join(name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn config_text(metadata: &str, audio: &str) -> String {
        format!(
            "version: 0.5.1\n\
             presentations:\n\
             \x20 - type: home\n\
             \x20   simplified: false\n\
             \x20   metadata: {metadata}\n\
             \x20   audio: {audio}\n\
             \x20   offset: 0.0\n\
             \x20   bedInstances:\n\
             \x20     - channels:\n\
             \x20         - channel: LFE\n\
             \x20           ID: 3\n\
             \x20   objects:\n\
             \x20     - ID: 10\n"
        )
    }

    #[test]
    fn resolves_components_that_are_named_correctly() {
        let dir = fixture_dir("exact");
        let config = dir.join("t.1.atmos");
        fs::write(
            &config,
            config_text("t.1.atmos.metadata", "t.1.atmos.audio"),
        )
        .unwrap();
        fs::write(dir.join("t.1.atmos.metadata"), "events:\n  - ID: 10\n").unwrap();
        fs::write(dir.join("t.1.atmos.audio"), []).unwrap();

        let set = MasterSet::open(&config).unwrap();
        assert!(matches!(set.components[0].metadata, Component::Exact(_)));
        assert!(set.components[0].audio.is_present());
        assert_eq!(set.read_events(0).unwrap().events.len(), 1);
    }

    #[test]
    fn rescues_a_stale_reference_and_says_so() {
        let dir = fixture_dir("stale");
        let config = dir.join("t.1.atmos");
        fs::write(&config, config_text("t.atmos.metadata", "t.atmos.audio")).unwrap();
        fs::write(dir.join("t.1.atmos.metadata"), "events:\n  - ID: 10\n").unwrap();

        let set = MasterSet::open(&config).unwrap();
        assert!(set.components[0].metadata.is_stale());
        assert!(!set.components[0].audio.is_present());
        assert_eq!(set.read_events(0).unwrap().events.len(), 1);
    }

    #[test]
    fn a_missing_event_stream_names_what_was_referenced() {
        let dir = fixture_dir("missing");
        let config = dir.join("t.1.atmos");
        fs::write(&config, config_text("gone.metadata", "gone.audio")).unwrap();

        let set = MasterSet::open(&config).unwrap();
        let err = set.read_events(0).unwrap_err();
        assert!(err.to_string().contains("gone.metadata"), "{err}");
    }

    /// Read in the writer's shape or by the parser. None at all is the audio's.
    #[test]
    fn a_rate_of_nothing_is_refused_as_the_events_are_read() {
        let dir = fixture_dir("no-rate");
        let config = dir.join("t.atmos");
        fs::write(&config, config_text("t.atmos.metadata", "t.atmos.audio")).unwrap();
        for (head, fine) in [
            ("sampleRate: 0\n", false),
            ("sampleRate:   0\n", false),
            ("sampleRate: 48000\n", true),
            ("", true),
        ] {
            let events = format!("{head}events:\n  - ID: 10\n    samplePos: 0\n");
            fs::write(dir.join("t.atmos.metadata"), events).unwrap();
            let read = MasterSet::open(&config).unwrap().read_events(0);
            assert_eq!(read.is_ok(), fine, "{head}");
            if let Err(error) = read {
                assert!(error.to_string().contains("0 Hz"), "{error}");
            }
        }
    }

    /// By every command that reads the set itself, and not its projection.
    #[test]
    fn a_bed_channel_with_no_name_is_refused_with_the_events() {
        let dir = fixture_dir("no-name");
        let config = dir.join("t.atmos");
        fs::write(dir.join("t.atmos.metadata"), "events: []\n").unwrap();
        for (name, fine) in [
            ("L", true),
            ("Attic", true),
            ("''", false),
            ("\"  \"", false),
        ] {
            let text = config_text("t.atmos.metadata", "t.atmos.audio");
            let text = text.replace("channel: LFE", &format!("channel: {name}"));
            fs::write(&config, text).unwrap();
            let read = MasterSet::open(&config).unwrap().read_events(0);
            assert_eq!(read.is_ok(), fine, "{name}: {read:?}");
        }
    }

    /// Whatever command reads them, and before it does anything with them. Only
    /// what is said of the presentation's objects counts: nothing is made of the
    /// rest.
    #[test]
    fn events_that_state_no_value_are_refused_as_they_are_read() {
        let dir = fixture_dir("misstated");
        let config = dir.join("t.atmos");
        fs::write(&config, config_text("t.atmos.metadata", "t.atmos.audio")).unwrap();
        let read = |id: u32, said: &str| {
            let events = format!(
                "events:\n  - ID: 10\n    samplePos: 0\n    pos: [0, 0, 0]\n  - ID: {id}\n    \
                 samplePos: 77\n    {said}\n"
            );
            fs::write(dir.join("t.atmos.metadata"), events).unwrap();
            MasterSet::open(&config).unwrap().read_events(0)
        };
        for (said, named) in [
            ("pos: [0, 1]", "three coordinates"),
            ("pos: []", "three coordinates"),
            ("pos: [-inf, 1, 0]", "the position"),
            ("size: -inf", "the size"),
            ("size: nan", "the size"),
            ("size3D: [0, inf, 0]", "the size"),
            ("importance: nan", "the importance"),
            ("gain: 99999", "the gain"),
            ("gain: inf", "the gain"),
            ("gain: nan", "the gain"),
            ("screenFactor: inf", "the screen factor"),
        ] {
            let error = read(10, said).unwrap_err().to_string();
            assert!(error.contains(named), "{said}: {error}");
            assert!(error.contains("object 10 at sample 77"), "{said}: {error}");
            // Of no object of the presentation.
            assert!(read(11, said).is_ok(), "{said}");
        }
        for said in ["pos: [0, 1, 0]", "gain: -inf", "gain: -99999", "size: 1.0"] {
            assert!(read(10, said).is_ok(), "{said}");
        }
    }
}
