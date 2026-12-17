//! A FuzzyBoxes configuration as the kernels see it. Units pair up as (2g, 2g + 1); member j of
//! tiling t is shifted by ((t (2j + 1)) mod T) / T bins, as FuzzyBoxes.shifts. Only pairs are supported.

const MAX_TILINGS: usize = 32;

pub(crate) struct Boxes {
    pub(crate) bins: usize,
    pub(crate) tilings: usize,
    pub(crate) fuzziness: f32,
    pub(crate) delta: f32,
    // Multiplies a distance into the membership's slope: 1 for the cliff, 1 / eta for the ramp.
    pub(crate) scale: f32,
    pub(crate) reach: i32,
    pub(crate) window: usize,
    // Pairs split into contiguous groups; each group reads its own slice of the output columns.
    pub(crate) groups: usize,
    // offsets[member][t] in input units, as FuzzyTiling._offsets.
    pub(crate) offsets: [[f32; MAX_TILINGS]; 2],
}

impl Boxes {
    pub(crate) unsafe fn from(config: *const f32) -> Option<Boxes> {
        let (bins, tilings, fuzziness, members, ramp, groups) =
            (*config, *config.add(1), *config.add(2), *config.add(3), *config.add(4), *config.add(5));
        if members != 2.0 || bins < 1.0 || tilings < 1.0 || tilings as usize > MAX_TILINGS || groups < 1.0 {
            return None;
        }
        let ramp = match ramp {
            1.0 => true,
            0.0 => false,
            _ => return None,
        };
        let reach = fuzziness.ceil() as i32;
        let window = (2 * reach + 1) as usize;
        if window > 5 {
            return None;
        }
        let (bins, tilings) = (bins as usize, tilings as usize);
        let delta = 2.0 / bins as f32;
        let scale = if ramp { 1.0 / (fuzziness * delta) } else { 1.0 };
        let mut offsets = [[0.0f32; MAX_TILINGS]; 2];
        for member in 0..2 {
            for t in 0..tilings {
                offsets[member][t] = ((t * (2 * member + 1)) % tilings) as f32 / tilings as f32 * delta;
            }
        }
        Some(Boxes { bins, tilings, fuzziness, delta, scale, reach, window, groups: groups as usize, offsets })
    }

    pub(crate) fn cells(&self) -> usize {
        (self.bins + 1) * (self.bins + 1)
    }
}
