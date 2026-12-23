//! The band pixel by pixel, for judging a drawing rather than moving it.

use super::*;

impl Problem<'_> {
    /// Every pixel of the active runs (all the band's when nothing is active): its cell,
    /// whether a boundary cuts it, and its squared residual.
    pub(in crate::boundary_opt) fn visit_band(
        &self,
        band: &Band,
        mut f: impl FnMut(usize, bool, f64),
    ) {
        let mut rs = RunScratch::default();
        let mut run = |run: &Run| {
            let nf = run.nf as usize;
            let faces = &band.faces[run.fstart as usize..run.fstart as usize + nf];
            self.start_run(run, faces, &mut rs);
            let row = run.y as usize * self.w + run.x0 as usize;
            for i in 0..(run.x1 - run.x0 + 1) as usize {
                self.deposit(faces, row + i, (run.x0 as usize + i) as f64 + 0.5, &mut rs);
                let e = self.pixel_energy(band, run, i, &rs.cov[..nf], None);
                f(row + i, self.head[row + i] >= 0, e);
            }
        };
        match &self.active {
            Some(a) => a.runs.iter().for_each(|&r| run(&band.runs[r as usize])),
            None => band.runs.iter().for_each(run),
        }
    }
}
