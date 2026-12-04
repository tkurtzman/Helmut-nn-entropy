//! The state-symmetric soft/hard partition.
//!
//! A torsion is soft when it is broad in *every* state it is compared across,
//! judged by the circular order parameter
//!
//! ```text
//! R = |<exp(i phi)>|
//! ```
//!
//! which is 1 for a delta function and 0 for a free rotor. The rule is
//!
//! ```text
//! soft  <=>  R < cutoff in EVERY state
//! floor :    R < floor  in ANY   state  ->  soft regardless
//! otherwise hard
//! ```
//!
//! Only primary torsions are eligible; bonds, angles and phase angles are
//! always hard.
//!
//! Taking the **intersection** rather than the union or a per-state rule is
//! deliberate, and it is what makes the two end states of a transformation
//! comparable: both are described in the same coordinate sets. The costs are
//! asymmetric. Calling a marginal coordinate hard costs a Gaussian fit to a
//! broad unimodal distribution. Calling it soft costs nearest-neighbour bias
//! and variance, and moves every cross term it had to the hard block into the
//! soft block's own expansion.
//!
//! A *state* here is one end state of one replicate. Every end state of every
//! replicate goes into the intersection, and the resulting set is then applied
//! unchanged to each. Deriving it per replicate instead lets a torsion be soft
//! in one replicate and hard in another, so the replicates stop measuring the
//! same quantity and their spread conflates sampling noise with the partition
//! flipping.

use crate::bat_library::CoordinateKind;

/// Cutoff below which a torsion is broad enough to be soft, when it is broad
/// in every state.
pub const DEFAULT_CUTOFF: f64 = 0.90;

/// Cutoff below which a torsion is soft whatever the other states say.
pub const DEFAULT_FLOOR: f64 = 0.40;

/// Where the two thresholds of the rule are set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartitionOptions {
    /// Soft when `R` is below this in every state.
    pub cutoff: f64,
    /// Soft when `R` is below this in any one state.
    pub floor: f64,
}

impl Default for PartitionOptions {
    fn default() -> Self {
        Self {
            cutoff: DEFAULT_CUTOFF,
            floor: DEFAULT_FLOOR,
        }
    }
}

impl PartitionOptions {
    /// `Err` with a message when the thresholds cannot be used.
    pub fn check(&self) -> Result<(), String> {
        for (name, value) in [("cutoff", self.cutoff), ("floor", self.floor)] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!(
                    "the partition {name} is a mean resultant length, so it must be between 0 and 1, got {value}"
                ));
            }
        }
        if self.floor > self.cutoff {
            return Err(format!(
                "the partition floor ({}) is above the cutoff ({}), which would make a torsion soft by the floor that the cutoff had already made soft",
                self.floor, self.cutoff
            ));
        }
        Ok(())
    }
}

/// Why one coordinate ended up in the set it did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Below the cutoff in every state.
    Soft,
    /// Below the floor in at least one state, whatever the others said.
    SoftByFloor,
    /// Above the cutoff in at least one state, and never below the floor.
    /// The states disagreed, and the rule resolves that as hard.
    HardMigrating,
    /// Above the cutoff in every state.
    Hard,
}

impl Verdict {
    /// Whether this verdict puts the coordinate in the soft set.
    pub fn is_soft(self) -> bool {
        matches!(self, Self::Soft | Self::SoftByFloor)
    }

    /// "soft", "soft (floor)", "hard (migrates)" or "hard".
    pub fn name(self) -> &'static str {
        match self {
            Self::Soft => "soft",
            Self::SoftByFloor => "soft (floor)",
            Self::HardMigrating => "hard (migrates)",
            Self::Hard => "hard",
        }
    }
}

/// One eligible torsion, its `R` in each state, and the verdict.
#[derive(Clone, Debug)]
pub struct Candidate {
    /// Index among all the coordinates.
    pub coordinate: usize,
    /// Mean resultant length in each state, in the order the states were given.
    pub resultants: Vec<f64>,
    /// What the rule made of it.
    pub verdict: Verdict,
}

/// The partition and the evidence for it.
#[derive(Clone, Debug)]
pub struct Partition {
    /// Indices of the soft coordinates, ascending.
    pub soft: Vec<usize>,
    /// Every primary torsion, with its `R` in each state.
    pub candidates: Vec<Candidate>,
    /// Thresholds used.
    pub options: PartitionOptions,
}

impl Partition {
    /// Torsions the states disagreed about, which the rule made hard. Worth
    /// reporting: they are where the union rule would have differed, and on a
    /// peptide they are usually phi and psi.
    pub fn migrating(&self) -> Vec<usize> {
        self.candidates
            .iter()
            .filter(|c| c.verdict == Verdict::HardMigrating)
            .map(|c| c.coordinate)
            .collect()
    }
}

/// `R = |<exp(i phi)>|` for one periodic coordinate, in radians.
///
/// 1 when every frame has the same value, 0 for a uniform rotor. Returns 0 for
/// an empty slice, which reads as "no information", not "sharp".
pub fn resultant_length(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let (mut cos, mut sin) = (0.0, 0.0);
    for &value in values {
        cos += value.cos();
        sin += value.sin();
    }
    let n = values.len() as f64;
    ((cos / n).powi(2) + (sin / n).powi(2)).sqrt()
}

/// The soft set shared by every state in `states`.
///
/// `states[s][c]` holds the frames of coordinate `c` in state `s`; every state
/// must describe the same coordinates in the same order, which is what
/// `kinds` is checked against. A state may have a different number of frames
/// from the others.
///
/// Only [`CoordinateKind::Torsion`] is eligible. Phase angles are measured
/// from a primary torsion and are not independently broad; bonds and angles
/// are never soft.
pub fn partition(
    states: &[&[Vec<f64>]],
    kinds: &[CoordinateKind],
    options: &PartitionOptions,
) -> Result<Partition, String> {
    options.check()?;
    if states.is_empty() {
        return Err("the partition needs at least one state".to_string());
    }
    for (index, state) in states.iter().enumerate() {
        if state.len() != kinds.len() {
            return Err(format!(
                "state {} has {} coordinates but the topology describes {}",
                index + 1,
                state.len(),
                kinds.len()
            ));
        }
    }
    let candidates: Vec<Candidate> = kinds
        .iter()
        .enumerate()
        .filter(|(_, kind)| matches!(kind, CoordinateKind::Torsion))
        .map(|(coordinate, _)| {
            let resultants: Vec<f64> = states
                .iter()
                .map(|state| resultant_length(&state[coordinate]))
                .collect();
            // Below the floor anywhere beats everything else, so test it first.
            let verdict = if resultants.iter().any(|&r| r < options.floor) {
                Verdict::SoftByFloor
            } else if resultants.iter().all(|&r| r < options.cutoff) {
                Verdict::Soft
            } else if resultants.iter().any(|&r| r < options.cutoff) {
                Verdict::HardMigrating
            } else {
                Verdict::Hard
            };
            Candidate {
                coordinate,
                resultants,
                verdict,
            }
        })
        .collect();
    let soft = candidates
        .iter()
        .filter(|c| c.verdict.is_soft())
        .map(|c| c.coordinate)
        .collect();
    Ok(Partition {
        soft,
        candidates,
        options: *options,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// `n` values spread evenly over the whole circle.
    fn rotor(n: usize) -> Vec<f64> {
        (0..n).map(|i| -PI + 2.0 * PI * i as f64 / n as f64).collect()
    }

    /// `n` values all equal to `centre`.
    fn sharp(n: usize, centre: f64) -> Vec<f64> {
        vec![centre; n]
    }

    /// `n` values spread evenly over +-1.5 rad, so `R = sin(1.5)/1.5 = 0.665`:
    /// broad enough to be below the cutoff, far enough above the floor that only the
    /// agreement between states decides it.
    fn broad(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| -1.5 + 3.0 * i as f64 / (n - 1) as f64)
            .collect()
    }

    #[test]
    fn resultant_is_one_for_a_delta_and_zero_for_a_rotor() {
        assert!((resultant_length(&sharp(100, 0.7)) - 1.0).abs() < 1e-12);
        assert!(resultant_length(&rotor(1000)) < 1e-12);
    }

    #[test]
    fn resultant_does_not_care_where_the_circle_is_cut() {
        // Values straddling +-pi must not look broad just from the wrap.
        let straddling: Vec<f64> = (0..100)
            .map(|i| {
                let x = PI - 0.01 + 0.0002 * i as f64;
                if x > PI { x - 2.0 * PI } else { x }
            })
            .collect();
        assert!(resultant_length(&straddling) > 0.999);
    }

    #[test]
    fn the_test_distributions_sit_where_the_thresholds_need_them() {
        // Guards the tests below: `broad` must fall between floor and cutoff, or they
        // would be testing the floor instead of the intersection.
        let r = resultant_length(&broad(1000));
        assert!(r > DEFAULT_FLOOR && r < DEFAULT_CUTOFF, "R = {r}");
        assert!(resultant_length(&sharp(1000, 0.0)) > DEFAULT_CUTOFF);
    }

    #[test]
    fn a_torsion_broad_in_only_one_state_is_hard() {
        let kinds = vec![CoordinateKind::Torsion];
        // Broad in state 1, sharp in state 2: the states disagree.
        let broad = vec![broad(1000)];
        let tight = vec![sharp(1000, 0.0)];
        let found = partition(&[&broad, &tight], &kinds, &PartitionOptions::default()).unwrap();
        assert!(found.soft.is_empty(), "{found:?}");
        assert_eq!(found.candidates[0].verdict, Verdict::HardMigrating);
        assert_eq!(found.migrating(), vec![0]);
    }

    #[test]
    fn the_floor_overrides_a_state_that_looks_sharp() {
        let kinds = vec![CoordinateKind::Torsion];
        let free = vec![rotor(1000)];
        let tight = vec![sharp(1000, 0.0)];
        let found = partition(&[&free, &tight], &kinds, &PartitionOptions::default()).unwrap();
        assert_eq!(found.soft, vec![0]);
        assert_eq!(found.candidates[0].verdict, Verdict::SoftByFloor);
    }

    #[test]
    fn only_primary_torsions_are_eligible() {
        // A bond, an angle and a phase angle, all with free-rotor-like spread.
        let kinds = vec![
            CoordinateKind::Bond,
            CoordinateKind::Angle,
            CoordinateKind::PhaseAngle { reference: 3 },
            CoordinateKind::Torsion,
        ];
        let state = vec![rotor(500), rotor(500), rotor(500), rotor(500)];
        let found = partition(&[&state], &kinds, &PartitionOptions::default()).unwrap();
        assert_eq!(found.soft, vec![3]);
        assert_eq!(found.candidates.len(), 1);
    }

    #[test]
    fn adding_a_state_can_only_shrink_the_soft_set() {
        let kinds = vec![CoordinateKind::Torsion, CoordinateKind::Torsion];
        let a = vec![broad(1000), broad(1000)];
        let b = vec![broad(1000), sharp(1000, 0.3)];
        let one = partition(&[&a], &kinds, &PartitionOptions::default()).unwrap();
        let two = partition(&[&a, &b], &kinds, &PartitionOptions::default()).unwrap();
        assert_eq!(one.soft, vec![0, 1]);
        assert_eq!(two.soft, vec![0]);
        assert!(two.soft.iter().all(|i| one.soft.contains(i)));
    }

    #[test]
    fn the_order_of_the_states_does_not_matter() {
        let kinds = vec![CoordinateKind::Torsion, CoordinateKind::Torsion];
        let a = vec![broad(1000), sharp(1000, 0.0)];
        let b = vec![sharp(1000, 0.1), broad(1000)];
        let forward = partition(&[&a, &b], &kinds, &PartitionOptions::default()).unwrap();
        let backward = partition(&[&b, &a], &kinds, &PartitionOptions::default()).unwrap();
        assert_eq!(forward.soft, backward.soft);
    }

    #[test]
    fn a_floor_above_the_cutoff_is_refused() {
        let options = PartitionOptions {
            cutoff: 0.4,
            floor: 0.9,
        };
        assert!(options.check().is_err());
    }

    #[test]
    fn a_state_with_the_wrong_number_of_coordinates_is_refused() {
        let kinds = vec![CoordinateKind::Torsion, CoordinateKind::Torsion];
        let short = vec![rotor(10)];
        assert!(partition(&[&short], &kinds, &PartitionOptions::default()).is_err());
    }
}
