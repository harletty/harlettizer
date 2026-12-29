//! Sums of products of whole rows, that the fit of the matrices spends its time in.
//!
//! What a sum of numbers comes to depends on the order they are added in. Each sum
//! here is added up in the order it is said to have, whatever is worked on beside it:
//! several go side by side, and none waits for another.

use crate::wide::wide;

/// Rows, or columns, that are worked on at once.
pub(crate) const TOGETHER: usize = 4;

/// Samples in what [`dots`] sums.
pub(crate) const LENGTH: usize = 64;

/// The products of some samples with each of others: each in eight sums, of every
/// eighth, and then those.
#[inline(always)]
pub(crate) fn dots<const N: usize>(a: &[f32; LENGTH], others: [&[f32; LENGTH]; N]) -> [f64; N] {
    let lanes = lanes(a, others);
    // Beside one another, for them to be added up side by side.
    let mut beside = [[0.0; N]; 8];
    for (n, lanes) in lanes.iter().enumerate() {
        for (beside, lane) in beside.iter_mut().zip(lanes) {
            beside[n] = *lane;
        }
    }
    let mut sums = [-0.0; N];
    for lane in beside {
        for (sum, lane) in sums.iter_mut().zip(lane) {
            *sum += f64::from(lane);
        }
    }
    sums
}

/// The eight sums of each of [`dots`].
///
/// This is apart so that the compiler has each in vectors of its own. Along with what
/// becomes of them, it has half as much in each.
#[inline(never)]
fn lanes<const N: usize>(a: &[f32; LENGTH], others: [&[f32; LENGTH]; N]) -> [[f32; 8]; N] {
    wide!(lanes_here(a, others))
}

#[inline(always)]
fn lanes_here<const N: usize>(a: &[f32; LENGTH], others: [&[f32; LENGTH]; N]) -> [[f32; 8]; N] {
    let mut lanes = [[0.0; 8]; N];
    let others = others.map(|other| other.as_chunks::<8>().0);
    for (at, a) in a.as_chunks::<8>().0.iter().enumerate() {
        for (lanes, other) in lanes.iter_mut().zip(&others) {
            for ((lane, a), b) in lanes.iter_mut().zip(a).zip(&other[at]) {
                *lane += a * b;
            }
        }
    }
    lanes
}

/// The product of two rows: in four sums, of every fourth, then those, and then what
/// is left.
pub(crate) fn product(a: &[f64], b: &[f64]) -> f64 {
    let [sum] = products([a], b);
    sum
}

/// [`product`] of some rows with one.
#[inline(always)]
pub(crate) fn products<const N: usize>(rows: [&[f64]; N], by: &[f64]) -> [f64; N] {
    let lanes = fours(rows, by);
    let mut sums = [-0.0; N];
    for lane in 0..4 {
        for (sum, lanes) in sums.iter_mut().zip(&lanes) {
            *sum += lanes[lane];
        }
    }
    let whole = by.len() - by.len() % 4;
    for (sum, row) in sums.iter_mut().zip(rows) {
        let mut last = -0.0;
        for (a, b) in row[whole..].iter().zip(&by[whole..]) {
            last += a * b;
        }
        *sum += last;
    }
    sums
}

/// The four sums of each of [`products`], of the fours there are. It is apart as
/// [`lanes`] is.
#[inline(never)]
fn fours<const N: usize>(rows: [&[f64]; N], by: &[f64]) -> [[f64; 4]; N] {
    wide!(fours_here(rows, by))
}

#[inline(always)]
fn fours_here<const N: usize>(rows: [&[f64]; N], by: &[f64]) -> [[f64; 4]; N] {
    let mut lanes = [[0.0; 4]; N];
    let by = by.as_chunks::<4>().0;
    let rows = rows.map(|row| &row.as_chunks::<4>().0[..by.len()]);
    for (at, by) in by.iter().enumerate() {
        for (lanes, row) in lanes.iter_mut().zip(&rows) {
            for ((lane, a), b) in lanes.iter_mut().zip(&row[at]).zip(by) {
                *lane += a * b;
            }
        }
    }
    lanes
}

/// [`product`] of each row of a matrix with one, in turn.
pub(crate) fn times(rows: &[f64], by: &[f64], mut give: impl FnMut(usize, f64)) {
    let order = by.len();
    let mut some = rows.chunks_exact(TOGETHER * order);
    let mut at = 0;
    for rows in &mut some {
        let mut all = [&rows[..order]; TOGETHER];
        for (one, row) in all.iter_mut().zip(rows.chunks_exact(order)) {
            *one = row;
        }
        for sum in products(all, by) {
            give(at, sum);
            at += 1;
        }
    }
    for row in some.remainder().chunks_exact(order) {
        give(at, product(row, by));
        at += 1;
    }
}

/// Add rows to one, each times something, in turn.
pub(crate) fn add_rows(sums: &mut [f64], rows: &[(f64, &[f64])]) {
    wide!(add_rows_here(sums, rows))
}

#[inline(always)]
fn add_rows_here(sums: &mut [f64], rows: &[(f64, &[f64])]) {
    let (some, rest) = rows.as_chunks::<4>();
    for rows in some {
        add_some(sums, rows);
    }
    let (some, rest) = rest.as_chunks::<2>();
    for rows in some {
        add_some(sums, rows);
    }
    for row in rest {
        add_some(sums, &[*row]);
    }
}

#[inline(always)]
fn add_some<const N: usize>(sums: &mut [f64], rows: &[(f64, &[f64]); N]) {
    let count = sums.len();
    let rows = rows.map(|(by, row)| (by, &row[..count]));
    for (at, sum) in sums.iter_mut().enumerate() {
        for (by, row) in &rows {
            *sum += by * row[at];
        }
    }
}

/// Columns that are solved for side by side.
pub(crate) const COLUMNS: usize = 8;

/// Rows of those that are worked on at once.
const ROWS: usize = 2;

/// The products of some columns with others over some rows: of the first of them, so
/// many from `first` on, and of the second from `column` on. Each sum goes down.
#[inline(always)]
fn over<const R: usize, const C: usize>(
    rows: &[f64],
    order: usize,
    [first, column]: [usize; 2],
) -> [[f64; C]; R] {
    let mut sums = [[-0.0; C]; R];
    for row in rows.chunks_exact(order) {
        let (by, _) = row[first..].split_first_chunk::<R>().expect("so many");
        let (of, _) = row[column..].split_first_chunk::<C>().expect("so many");
        for (sums, by) in sums.iter_mut().zip(by) {
            for (sum, of) in sums.iter_mut().zip(of) {
                *sum += by * of;
            }
        }
    }
    sums
}

/// Have the upper triangle of a symmetric matrix be that whose mirror times it is the
/// matrix (Cholesky). Only that half is read. Nothing on the diagonal is the root of
/// less than `least`.
///
/// The caller first adds something in proportion to the diagonal, as a share of the mean
/// energy of the signals: the products of signals that are the same have no inverse, and by
/// rounding their gains would have no end. `least` is for silence alone.
///
/// Each sum is over the rows above, from the first on.
pub(crate) fn factor(values: &mut [f64], order: usize, least: f64) {
    wide!(factor_here(values, order, least))
}

#[inline(always)]
fn factor_here(values: &mut [f64], order: usize, least: f64) {
    let some = order - order % TOGETHER;
    for first in (0..some).step_by(TOGETHER) {
        factor_rows::<TOGETHER>(values, order, first, least);
    }
    for first in some..order {
        factor_rows::<1>(values, order, first, least);
    }
}

/// [`factor`] of so many rows, once those above are done.
#[inline(always)]
fn factor_rows<const R: usize>(values: &mut [f64], order: usize, first: usize, least: f64) {
    let (above, rows) = values.split_at_mut(first * order);
    let rows = &mut rows[..R * order];
    let mut column = first;
    while order - column >= TOGETHER {
        factor_tile::<R, TOGETHER>(above, rows, order, [first, column], least);
        column += TOGETHER;
    }
    while column < order {
        factor_tile::<R, 1>(above, rows, order, [first, column], least);
        column += 1;
    }
}

/// [`factor_rows`] of so many columns. The first has the diagonal.
#[inline(always)]
fn factor_tile<const R: usize, const C: usize>(
    above: &[f64],
    rows: &mut [f64],
    order: usize,
    [first, column]: [usize; 2],
    least: f64,
) {
    let mut sums = over::<R, C>(above, order, [first, column]);
    for r in 0..R {
        let (done, row) = rows.split_at_mut(r * order);
        for done in done.chunks_exact(order) {
            let by = done[first + r];
            for (sum, of) in sums[r].iter_mut().zip(&done[column..]) {
                *sum += by * of;
            }
        }
        let own = first + r;
        if column == first {
            // What is added to it keeps it over nothing but for rounding.
            row[own] = (row[own] - sums[r][r]).max(least).sqrt();
        }
        let by = row[own];
        let to = &mut row[column..][..C];
        let new: [f64; C] = std::array::from_fn(|c| (to[c] - sums[r][c]) / by);
        let from = if column == first { r + 1 } else { 0 };
        to[from..].copy_from_slice(&new[from..]);
    }
}

/// Solve for some columns, side by side: the products of two such halves are those of
/// one side with the solution of the other. `factor` is of [`factor`].
pub(crate) fn half<const C: usize>(factor: &[f64], order: usize, columns: &mut [[f64; C]]) {
    wide!(half_here(factor, order, columns))
}

#[inline(always)]
fn half_here<const C: usize>(factor: &[f64], order: usize, columns: &mut [[f64; C]]) {
    let some = order - order % ROWS;
    for first in (0..some).step_by(ROWS) {
        half_of_rows::<ROWS, C>(factor, order, first, columns);
    }
    for first in some..order {
        half_of_rows::<1, C>(factor, order, first, columns);
    }
}

#[inline(always)]
fn half_of_rows<const R: usize, const C: usize>(
    factor: &[f64],
    order: usize,
    first: usize,
    columns: &mut [[f64; C]],
) {
    let (above, rows) = columns.split_at_mut(first);
    let mut sums = [[-0.0; C]; R];
    for (factors, of) in factor.chunks_exact(order).zip(&*above) {
        let (by, _) = factors[first..].split_first_chunk::<R>().expect("so many");
        for (sums, by) in sums.iter_mut().zip(by) {
            for (sum, of) in sums.iter_mut().zip(of) {
                *sum += by * of;
            }
        }
    }
    for r in 0..R {
        let (done, row) = rows.split_at_mut(r);
        let factors = |k: usize| factor[(first + k) * order + first + r];
        for (k, of) in done.iter().enumerate() {
            let by = factors(k);
            for (sum, of) in sums[r].iter_mut().zip(of) {
                *sum += by * of;
            }
        }
        let own = factors(r);
        for (x, sum) in row[0].iter_mut().zip(&sums[r]) {
            *x = (*x - sum) / own;
        }
    }
}

/// The rest of the way to the solution, after [`half`].
pub(crate) fn other_half<const C: usize>(factor: &[f64], order: usize, columns: &mut [[f64; C]]) {
    wide!(other_half_here(factor, order, columns))
}

#[inline(always)]
fn other_half_here<const C: usize>(factor: &[f64], order: usize, columns: &mut [[f64; C]]) {
    let some = order - order % ROWS;
    for first in (some..order).rev() {
        other_half_of_rows::<1, C>(factor, order, first, columns);
    }
    for first in (0..some).step_by(ROWS).rev() {
        other_half_of_rows::<ROWS, C>(factor, order, first, columns);
    }
}

#[inline(always)]
fn other_half_of_rows<const R: usize, const C: usize>(
    factor: &[f64],
    order: usize,
    first: usize,
    columns: &mut [[f64; C]],
) {
    let (rows, under) = columns[first..].split_at_mut(R);
    let factors: [&[f64]; R] =
        std::array::from_fn(|r| &factor[(first + r) * order + first..][..order - first]);
    let mut left: [[f64; C]; R] = std::array::from_fn(|r| rows[r]);
    let behind = factors.map(|factors| &factors[R..][..under.len()]);
    for (k, of) in under.iter().enumerate().rev() {
        for (left, factors) in left.iter_mut().zip(&behind) {
            let by = factors[k];
            for (left, of) in left.iter_mut().zip(of) {
                *left -= of * by;
            }
        }
    }
    for r in (0..R).rev() {
        let value = left[r].map(|x| x / factors[r][r]);
        rows[r] = value;
        for (left, factors) in left[..r].iter_mut().zip(&factors) {
            for (left, value) in left.iter_mut().zip(&value) {
                *left -= value * factors[r];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Noise;

    /// A symmetric matrix whose factor there is, and some columns.
    fn problem(order: usize) -> (Vec<f64>, Vec<[f64; COLUMNS]>) {
        let mut noise = Noise::new(order as u64);
        let rows: Vec<Vec<f64>> = (0..order)
            .map(|_| (0..order + 3).map(|_| noise.next()).collect())
            .collect();
        let of = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let values = rows.iter().flat_map(|a| rows.iter().map(|b| of(a, b)));
        let columns = (0..order).map(|_| std::array::from_fn(|_| noise.next()));
        (values.collect(), columns.collect())
    }

    /// Every sum is that of the text of the method, to the bit: one number after the
    /// other, whatever goes side by side.
    #[test]
    fn what_goes_side_by_side_is_what_each_is_alone() {
        for order in [1, 2, 3, 5, 9, 12, 24, 60, 108] {
            let (values, columns) = problem(order);
            let at = |row: usize, column: usize| row * order + column;
            let mut one = values.clone();
            for column in 0..order {
                let sum: f64 = (0..column).map(|k| one[at(column, k)].powi(2)).sum();
                one[at(column, column)] = (one[at(column, column)] - sum).max(1e-18).sqrt();
                for row in column + 1..order {
                    let both = (0..column).map(|k| one[at(row, k)] * one[at(column, k)]);
                    let sum: f64 = both.sum();
                    one[at(row, column)] = (one[at(row, column)] - sum) / one[at(column, column)];
                }
            }
            let mut other = values.clone();
            factor(&mut other, order, 1e-18);
            let mut narrow = values.clone();
            factor_here(&mut narrow, order, 1e-18);
            assert_eq!(narrow, other, "with what registers there are");
            for row in 0..order {
                for column in 0..=row {
                    assert_eq!(one[at(row, column)], other[at(column, row)], "{order}");
                }
            }
            let mut solved = columns.clone();
            half(&other, order, &mut solved);
            let halves = solved.clone();
            other_half(&other, order, &mut solved);
            let mut narrow = columns.clone();
            half_here(&other, order, &mut narrow);
            assert_eq!(narrow, halves);
            other_half_here(&other, order, &mut narrow);
            assert_eq!(narrow, solved);
            for n in 0..COLUMNS {
                let mut x: Vec<f64> = columns.iter().map(|row| row[n]).collect();
                for row in 0..order {
                    let sum: f64 = (0..row).map(|k| one[at(row, k)] * x[k]).sum();
                    x[row] = (x[row] - sum) / one[at(row, row)];
                }
                assert!(
                    x.iter().zip(&halves).all(|(x, row)| *x == row[n]),
                    "{order}"
                );
                for row in (0..order).rev() {
                    x[row] /= one[at(row, row)];
                    for k in 0..row {
                        x[k] -= x[row] * one[at(row, k)];
                    }
                }
                assert!(
                    x.iter().zip(&solved).all(|(x, row)| *x == row[n]),
                    "{order}"
                );
            }
        }
    }

    #[test]
    fn sums_are_those_of_one_after_the_other() {
        let mut noise = Noise::new(5);
        let samples: Vec<[f32; LENGTH]> = (0..5)
            .map(|_| std::array::from_fn(|_| noise.next() as f32))
            .collect();
        let [a, others @ ..] = &samples[..] else {
            unreachable!()
        };
        let all: [_; 4] = std::array::from_fn(|n| &others[n]);
        for (sum, other) in dots(a, all).iter().zip(others) {
            let lane = |lane: usize| -> f32 {
                let both = a.iter().zip(other).skip(lane).step_by(8);
                both.fold(0.0, |sum, (a, b)| sum + a * b)
            };
            assert_eq!(*sum, (0..8).map(|n| f64::from(lane(n))).sum::<f64>());
        }
        let row = |noise: &mut Noise| -> Vec<f64> { (0..27).map(|_| noise.next()).collect() };
        let rows: Vec<_> = (0..7).map(|_| row(&mut noise)).collect();
        let by = row(&mut noise);
        let all: Vec<f64> = rows.concat();
        times(&all, &by, |at, sum| {
            let lane = |lane: usize| -> f64 {
                let both = rows[at][..24].iter().zip(&by).skip(lane).step_by(4);
                both.fold(0.0, |sum, (a, b)| sum + a * b)
            };
            let last = (24..27).map(|n| rows[at][n] * by[n]).sum::<f64>();
            assert_eq!(sum, (0..4).map(lane).sum::<f64>() + last);
        });
        let terms: Vec<_> = rows.iter().map(|row| (0.3 * row[0], &row[..])).collect();
        let (mut some, mut one) = (by.clone(), by.clone());
        add_rows(&mut some, &terms);
        for (weight, row) in &terms {
            one.iter_mut()
                .zip(*row)
                .for_each(|(sum, x)| *sum += weight * x);
        }
        assert_eq!(some, one);
        some.copy_from_slice(&by);
        add_rows_here(&mut some, &terms);
        assert_eq!(some, one, "with what registers there are");
        let four = [0, 1, 2, 3].map(|n| &rows[n][..]);
        assert_eq!(fours(four, &by), fours_here(four, &by));
    }

    /// Rows that are all the same leave nothing on the diagonal but the first, and
    /// what is less than nothing is no root either.
    #[test]
    fn a_matrix_without_a_factor_has_one_of_the_least() {
        for (order, across) in [(1, 1.0), (3, 1.0), (6, 1.0), (9, 1.0), (2, 2.0)] {
            let at = |n: usize| (n / order, n % order);
            let one = |n: usize| if at(n).0 == at(n).1 { 1.0 } else { across };
            let mut values: Vec<f64> = (0..order * order).map(one).collect();
            factor(&mut values, order, 0.25);
            for (n, &value) in values.iter().enumerate() {
                let wanted = match at(n) {
                    (0, 0) => 1.0,
                    (0, _) => across,
                    (row, column) if row == column => 0.5,
                    (row, column) if row < column => 0.0,
                    _ => continue,
                };
                assert_eq!(value, wanted, "{order}: {:?}", at(n));
            }
        }
    }

    /// Nine signals that are the same, however loud, share the work once each has a
    /// little of its own.
    #[test]
    fn signals_that_are_the_same_have_gains() {
        const ORDER: usize = 9;
        let mut noise = Noise::new(7);
        for level in [1.0, 1e-2, 1e-4, 1e-6].repeat(20) {
            let sound: Vec<f64> = (0..64).map(|_| level * noise.next()).collect();
            let energy: f64 = sound.iter().map(|x| x * x).sum();
            let mut values = vec![energy; ORDER * ORDER];
            let own = values.iter_mut().step_by(ORDER + 1);
            own.for_each(|own| *own += 1e-4 * energy + 1e-18);
            factor(&mut values, ORDER, 1e-18);
            // An object that is the sound too.
            let mut gains = [[energy; COLUMNS]; ORDER];
            half(&values, ORDER, &mut gains);
            other_half(&values, ORDER, &mut gains);
            let near = |gain: &f64| (gain * ORDER as f64 - 1.0).abs() < 1e-3;
            assert!(gains.iter().flatten().all(near), "{level}: {gains:?}");
        }
    }
}
