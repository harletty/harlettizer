//! Always check fingerprints from the scalar 1.6.1 driver. With the driver
//! output available also compare every intermediate value and packet byte.
use hz_opus::{bands, input::Preemphasis, mdct, range::RangeEncoder};

fn word(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    *seed
}

struct Oracle {
    data: Option<Vec<u8>>,
    offset: usize,
    hash: u64,
}

const BASIS: u64 = 0xcbf29ce484222325;

impl Oracle {
    fn check(&mut self, case: usize, stage: &str, bytes: &[u8]) {
        let end = self.offset + bytes.len();
        if let Some(data) = &self.data {
            assert_eq!(
                bytes,
                &data[self.offset..end],
                "case {case}, {stage}, byte {}",
                self.offset
            );
        }
        self.offset = end;
        for &b in bytes {
            self.hash = (self.hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }

    fn floats(&mut self, case: usize, name: &str, x: &[f32]) {
        for v in x {
            self.check(case, name, &v.to_le_bytes());
        }
    }

    fn fingerprint(&mut self, expected: u64) {
        assert_eq!(
            self.hash, expected,
            "reference block ending at {}",
            self.offset
        );
        self.hash = BASIS;
    }
}

#[test]
fn scalar_reference() {
    let mut reference = Oracle {
        data: std::env::var_os("HZ_OPUS_REFERENCE").map(|path| std::fs::read(path).unwrap()),
        offset: 0,
        hash: BASIS,
    };
    let mut seed = 41;
    let mut filter = Preemphasis::default();
    for (n, expected) in [
        (120, 0x729a50a542e1f10d),
        (240, 0x559adb0516eeeae9),
        (480, 0x3846488e7a226bdb),
        (960, 0xd62452422fde3132),
    ] {
        for case in 0..32 {
            let pcm: Vec<_> = (0..2 * (n + 120))
                .map(|_| ((word(&mut seed) >> 8) as i32 - 8388608) as f32 / 8388608.)
                .collect();
            let mut input = vec![0.; n + 120];
            let mut freq = vec![0.; n];
            let mut unit = vec![0.; n];
            filter.process(&pcm, 2, case % 2, &mut input).unwrap();
            reference.floats(case, "pre-emphasis", &input);
            mdct::forward(&input, &mut freq, case % 2 == 1).unwrap();
            reference.floats(case, "MDCT", &freq);
            let amp = bands::normalise(&freq, &mut unit).unwrap();
            reference.floats(case, "amplitudes", &amp);
            reference.floats(case, "normalised bands", &unit);
        }
        reference.fingerprint(expected);
    }

    let mut seed = 17;
    for case in 0..256 {
        let mut buf = [0xa5; 512];
        let mut enc = RangeEncoder::new(&mut buf);
        enc.uint(0, 8).unwrap();
        for i in 0..96 {
            let v = word(&mut seed);
            if i == case % 96 {
                enc.patch((case % 8) as u8, 3).unwrap();
            }
            match i % 7 {
                0 => enc.bit(v >> 31 != 0, 1 + v % 15).unwrap(),
                1 => enc.icdf((v % 4) as usize, &[193u8, 109, 55, 0], 8).unwrap(),
                2 => enc
                    .icdf((v % 4) as usize, &[30001u16, 1131, 1000, 0], 15)
                    .unwrap(),
                3 => enc.uint(v % (v | 257), v | 257).unwrap(),
                4 => enc.bits(v & ((1 << (1 + v % 25)) - 1), 1 + v % 25).unwrap(),
                5 => {
                    let delta = enc
                        .laplace((v % 129) as i32 - 64, 8000 + v % 12000, 1000 + v % 10000)
                        .unwrap();
                    reference.check(case, "clipped energy", &delta.to_le_bytes());
                }
                _ => enc.interval(v % 17, v % 17 + 2, 19).unwrap(),
            }
            for (name, value) in [
                ("range", enc.final_range()),
                ("tell", enc.tell()),
                ("tell_frac", enc.tell_frac()),
            ] {
                reference.check(case, name, &value.to_le_bytes());
            }
        }
        let len = enc.tell().div_ceil(8);
        enc.shrink(len as usize).unwrap();
        let data = enc.finish().unwrap();
        reference.check(case, "payload length", &len.to_le_bytes());
        reference.check(case, "payload", data);
    }
    reference.fingerprint(0x63e1cdfe776b2f46);
    let mut seed = 59;
    let sizes = [(2, 128), (4, 64), (8, 12), (16, 6), (32, 5), (176, 3)];
    for case in 0..384 {
        let (n, k) = sizes[case % 6];
        let x: Vec<_> = (0..n)
            .map(|_| {
                let v = ((word(&mut seed) >> 8) as i32 - 8388608) as f32 / 134217728.;
                match case {
                    0..=5 => 0.,
                    6..=11 => 0.125,
                    _ => v,
                }
            })
            .collect();
        let mut y = vec![0; n];
        let yy = hz_opus::pvq::search(&x, k, &mut y).unwrap();
        assert_eq!(
            y.iter().map(|v| v.unsigned_abs() as usize).sum::<usize>(),
            k
        );
        reference.check(case, "squared norm", &yy.to_le_bytes());
        for v in &y {
            reference.check(case, "pulse", &v.to_le_bytes());
        }
        let mut buf = [0; 5];
        let mut enc = RangeEncoder::new(&mut buf);
        enc.pulses(&y).unwrap();
        reference.check(case, "CWRS payload", enc.finish().unwrap());
    }
    reference.fingerprint(0x4638d33d654aa6fd);
    if let Some(data) = reference.data {
        assert_eq!(reference.offset, data.len())
    }
}
