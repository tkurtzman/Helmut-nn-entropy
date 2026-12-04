//! Kraskov-Stogbauer-Grassberger mutual information, algorithm 1.
//!
//! ```text
//! I(X;Y) = psi(k) - < psi(n_x + 1) + psi(n_y + 1) > + psi(N)
//! ```
//!
//! where `eps_i` is the distance from point `i` to its `k`-th neighbour in the max norm
//! over the two axes, each axis using its own metric, and `n_x`, `n_y` count the points
//! lying strictly within `eps_i` on each axis alone.
//!
//! # Why not the difference of entropies
//!
//! The obvious estimator, `H(x) + H(y) - H(x,y)` with every term from
//! [`calculate_entropy`](crate::calculate_entropy), is what the soft block's own pair
//! terms use, and there it is the right choice: the same estimator appears on both sides
//! of a subtraction that cancels. Across the hard-soft boundary it is not. The three
//! entropies are estimated at three different effective resolutions and their biases do
//! not cancel, so on genuinely independent coordinates the sum comes out positive by a
//! few hundredths of a nat per pair and decays only as the sample grows. Summed over
//! `n_hard * n_soft` pairs that is a term of nats, swamping the signal.
//!
//! KSG uses one length scale per point for all three terms, which is what makes the
//! leading bias cancel by construction. Measured on this project's trajectories, over
//! 69 to 135 hard-soft pairs at 25,000 frames, a shuffled surrogate with every
//! hard-soft dependence destroyed returns -0.04 to +0.03 nats in total from KSG against
//! -0.75 to +0.70 nats from the difference of entropies. KSG needs no further
//! finite-sample correction at these sample sizes; the surrogate is a check, not a
//! correction to apply routinely.
//!
//! # Periodicity
//!
//! A periodic axis is handled by tiling: the tree holds each point shifted by `-P`, `0`
//! and `+P` along every periodic axis, and only the unshifted points are queried. This
//! is exact whenever `eps` stays below half the period, which it does by a wide margin
//! at any usable sample size, and it avoids the image-chasing the one-dimensional
//! estimator needs.

use std::num::NonZero;

use kiddo::ImmutableKdTree;
use kiddo::float::distance::Chebyshev;
use rayon::prelude::*;

use crate::CoordinateMetric;
use crate::bias::digamma;

/// Neighbours used by default. Kraskov et al. recommend 2 to 6: lower is less biased
/// and noisier, higher the reverse.
pub const DEFAULT_K: usize = 4;

/// Points placed in the tree per original point, per periodic axis.
const TILES: usize = 3;

/// `x` reduced into `[0, period)`, or returned unchanged on a linear axis.
fn fold(x: f64, metric: CoordinateMetric) -> f64 {
    match metric {
        CoordinateMetric::Linear => x,
        CoordinateMetric::Periodic { period } => x.rem_euclid(period),
    }
}

/// The shifts to tile an axis by: one copy for a linear axis, three for a periodic one.
fn shifts(metric: CoordinateMetric) -> Vec<f64> {
    match metric {
        CoordinateMetric::Linear => vec![0.0],
        CoordinateMetric::Periodic { period } => vec![-period, 0.0, period],
    }
}

/// For each point, how many of the others lie strictly within its own `eps` on this
/// axis. The point itself is excluded.
fn marginal_counts(values: &[f64], eps: &[f64], metric: CoordinateMetric) -> Vec<usize> {
    let mut sorted: Vec<f64> = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    // The same tiling as the tree uses, so a window that runs off one end of a periodic
    // axis still sees the points at the other.
    let tiled: Vec<f64> = match metric {
        CoordinateMetric::Linear => sorted,
        CoordinateMetric::Periodic { period } => {
            let mut out = Vec::with_capacity(sorted.len() * TILES);
            for shift in [-period, 0.0, period] {
                out.extend(sorted.iter().map(|v| v + shift));
            }
            out.sort_by(f64::total_cmp);
            out
        }
    };
    // Strictly inside: `lower` is the first index past everything at or below
    // `value - eps`, `upper` the first index at or above `value + eps`.
    let bound = |target: f64, strict_above: bool| -> usize {
        tiled.partition_point(|&v| {
            if strict_above {
                v <= target
            } else {
                v < target
            }
        })
    };
    values
        .iter()
        .zip(eps)
        .map(|(&value, &radius)| {
            let lower = bound(value - radius, true);
            let upper = bound(value + radius, false);
            // The point itself always falls in the window.
            upper.saturating_sub(lower).saturating_sub(1)
        })
        .collect()
}

/// Mutual information in nats between two coordinates over their first `frames_end`
/// frames.
///
/// The result may be slightly negative, which is the estimator reporting independence,
/// not an error.
pub fn mutual_information(
    x: &[f64],
    y: &[f64],
    metric_x: CoordinateMetric,
    metric_y: CoordinateMetric,
    k: usize,
) -> Result<f64, String> {
    let n = x.len().min(y.len());
    if k == 0 {
        return Err("KSG needs at least one neighbor, k = 0 was given".to_string());
    }
    if n <= k + 1 {
        return Err(format!("KSG with k = {k} needs more than {} frames, got {n}", k + 1));
    }
    let xs: Vec<f64> = x[..n].iter().map(|&v| fold(v, metric_x)).collect();
    let ys: Vec<f64> = y[..n].iter().map(|&v| fold(v, metric_y)).collect();

    let mut tiled: Vec<[f64; 2]> = Vec::with_capacity(n * TILES * TILES);
    for dx in shifts(metric_x) {
        for dy in shifts(metric_y) {
            tiled.extend(xs.iter().zip(&ys).map(|(&a, &b)| [a + dx, b + dy]));
        }
    }
    let tree: ImmutableKdTree<f64, 2> = ImmutableKdTree::new_from_slice(&tiled);
    // One more than k because the first neighbour returned is the point itself: it is in
    // the tree, as the unshifted copy.
    let wanted = NonZero::new(k + 1).expect("k + 1 is at least two");
    let eps: Vec<f64> = xs
        .iter()
        .zip(&ys)
        .map(|(&a, &b)| {
            let found = tree.nearest_n::<Chebyshev>(&[a, b], wanted);
            found
                .last()
                .map(|neighbor| neighbor.distance)
                .unwrap_or(0.0)
        })
        .collect();
    // Points sitting exactly on top of one another give eps = 0, which would count no
    // neighbours at all and make psi(1) the answer for every such point. That is a real
    // property of the data - a frozen or duplicated coordinate - not something to paper
    // over, so say so rather than return a number built on it.
    if eps.iter().all(|&e| e == 0.0) {
        return Err(
            "every frame has k identical neighbors in this pair, so KSG has no length scale: the coordinates are constant or the trajectory has duplicate frames"
                .to_string(),
        );
    }
    let nx = marginal_counts(&xs, &eps, metric_x);
    let ny = marginal_counts(&ys, &eps, metric_y);
    let mean: f64 = nx
        .iter()
        .zip(&ny)
        .map(|(&a, &b)| digamma(a as f64 + 1.0) + digamma(b as f64 + 1.0))
        .sum::<f64>()
        / n as f64;
    Ok(digamma(k as f64) - mean + digamma(n as f64))
}

/// Every pair's mutual information, `(hard, soft)` in the order the pairs are listed.
///
/// Evaluated in parallel: the pairs are independent, and there are `n_hard * n_soft` of
/// them, which is where the cost of including the cross terms sits.
pub fn pairwise(
    data: &[Vec<f64>],
    frames_end: usize,
    pairs: &[(usize, usize)],
    metrics: &[CoordinateMetric],
    k: usize,
) -> Result<Vec<f64>, String> {
    pairs
        .par_iter()
        .map(|&(a, b)| {
            let end = frames_end.min(data[a].len()).min(data[b].len());
            mutual_information(&data[a][..end], &data[b][..end], metrics[a], metrics[b], k)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    const TWO_PI: f64 = 2.0 * PI;
    const PERIODIC: CoordinateMetric = CoordinateMetric::Periodic { period: TWO_PI };
    const LINEAR: CoordinateMetric = CoordinateMetric::Linear;

    /// A reproducible uniform stream on [0, 1), good enough for a test.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }

        fn next_f64(&mut self) -> f64 {
            // SplitMix64.
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        }

        /// Box-Muller, one value at a time.
        fn normal(&mut self) -> f64 {
            let u = self.next_f64().max(1e-12);
            let v = self.next_f64();
            (-2.0 * u.ln()).sqrt() * (TWO_PI * v).cos()
        }
    }

    /// `n` draws from a bivariate normal with correlation `rho`.
    fn correlated(n: usize, rho: f64, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut rng = Rng::new(seed);
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for _ in 0..n {
            let a = rng.normal();
            let b = rng.normal();
            x.push(a);
            y.push(rho * a + (1.0 - rho * rho).sqrt() * b);
        }
        (x, y)
    }

    #[test]
    fn recovers_the_mutual_information_of_correlated_gaussians() {
        for rho in [0.0, 0.3, 0.6, 0.9] {
            let (x, y) = correlated(20_000, rho, 7);
            let want = -0.5 * (1.0 - rho * rho).ln();
            let got = mutual_information(&x, &y, LINEAR, LINEAR, DEFAULT_K).unwrap();
            assert!(
                (got - want).abs() < 0.02,
                "rho {rho}: want {want}, got {got}"
            );
        }
    }

    #[test]
    fn independent_periodic_coordinates_give_nearly_zero() {
        // This is the bias that rules out the difference-of-entropies form here: it
        // returns about +0.03 nats per pair on the same data.
        let mut rng = Rng::new(11);
        let n = 20_000;
        let x: Vec<f64> = (0..n).map(|_| rng.next_f64() * TWO_PI - PI).collect();
        let y: Vec<f64> = (0..n).map(|_| rng.next_f64() * TWO_PI - PI).collect();
        let got = mutual_information(&x, &y, PERIODIC, PERIODIC, DEFAULT_K).unwrap();
        assert!(got.abs() < 0.02, "expected near zero, got {got}");
    }

    #[test]
    fn a_periodic_axis_does_not_care_where_the_circle_is_cut() {
        let n = 8_000;
        let mut rng = Rng::new(13);
        let phi: Vec<f64> = (0..n).map(|_| rng.next_f64() * TWO_PI - PI).collect();
        let x: Vec<f64> = phi.iter().map(|p| p.cos() + 0.3 * rng.normal()).collect();
        let here = mutual_information(&phi, &x, PERIODIC, LINEAR, DEFAULT_K).unwrap();
        // The same data with the cut moved by a third of a turn.
        let moved: Vec<f64> = phi.iter().map(|p| p + TWO_PI / 3.0).collect();
        let there = mutual_information(&moved, &x, PERIODIC, LINEAR, DEFAULT_K).unwrap();
        assert!(
            (here - there).abs() < 1e-9,
            "cut matters: {here} vs {there}"
        );
    }

    #[test]
    fn mutual_information_is_symmetric() {
        let (x, y) = correlated(5_000, 0.7, 17);
        let forward = mutual_information(&x, &y, LINEAR, LINEAR, DEFAULT_K).unwrap();
        let backward = mutual_information(&y, &x, LINEAR, LINEAR, DEFAULT_K).unwrap();
        assert!((forward - backward).abs() < 1e-9);
    }

    #[test]
    fn a_shuffle_destroys_the_dependence() {
        let (x, y) = correlated(10_000, 0.8, 23);
        let paired = mutual_information(&x, &y, LINEAR, LINEAR, DEFAULT_K).unwrap();
        // Reversing one side keeps both marginals and breaks the pairing.
        let reversed: Vec<f64> = y.iter().rev().copied().collect();
        let shuffled = mutual_information(&x, &reversed, LINEAR, LINEAR, DEFAULT_K).unwrap();
        // rho = 0.8 means I = -0.5 ln(1 - 0.64) = 0.511 nats.
        assert!(paired > 0.45, "expected real dependence, got {paired}");
        assert!(shuffled.abs() < 0.02, "expected none, got {shuffled}");
    }

    #[test]
    fn a_constant_coordinate_carries_no_information() {
        // A frozen coordinate still has a length scale, set by the other axis, so this
        // is answered rather than refused: it shares nothing, and the estimator says so.
        let flat = vec![1.0; 2_000];
        let (x, _) = correlated(2_000, 0.0, 29);
        let got = mutual_information(&flat, &x, LINEAR, LINEAR, DEFAULT_K).unwrap();
        assert!(got.abs() < 0.05, "expected near zero, got {got}");
    }

    #[test]
    fn two_constant_coordinates_are_refused_rather_than_guessed_at() {
        // With no length scale on either axis there is nothing to estimate from.
        let flat = vec![1.0; 500];
        let also = vec![2.0; 500];
        assert!(mutual_information(&flat, &also, LINEAR, LINEAR, DEFAULT_K).is_err());
    }

    #[test]
    fn too_few_frames_is_refused() {
        let x = vec![0.0, 1.0, 2.0];
        let y = vec![0.0, 1.0, 2.0];
        assert!(mutual_information(&x, &y, LINEAR, LINEAR, DEFAULT_K).is_err());
    }
}
