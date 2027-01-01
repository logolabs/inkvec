//! Which pixels hold pieces, noted in any order and read back in pixel order.

/// A set of pixels: one bit each, and the rows and words that can hold any.
#[derive(Default)]
pub(in crate::boundary_opt) struct Cells {
    width: usize,
    /// Words to a row.
    words: usize,
    bits: Vec<u64>,
    /// The first and one past the last row and word noted.
    rows: (usize, usize),
    cols: (usize, usize),
}

/// No row or word yet.
const NONE: (usize, usize) = (usize::MAX, 0);

impl Cells {
    pub(in crate::boundary_opt) fn new(width: usize, height: usize) -> Cells {
        let words = width.div_ceil(64);
        Cells {
            width,
            words,
            bits: vec![0; words * height],
            rows: NONE,
            cols: NONE,
        }
    }

    pub(super) fn add(&mut self, x: usize, y: usize) {
        let k = x / 64;
        self.bits[y * self.words + k] |= 1 << (x % 64);
        self.rows = (self.rows.0.min(y), self.rows.1.max(y + 1));
        self.cols = (self.cols.0.min(k), self.cols.1.max(k + 1));
    }

    /// Move the pixels, in order, to `out` (replacing what it held).
    pub(super) fn take(&mut self, out: &mut Vec<usize>) {
        out.clear();
        for y in self.rows.0..self.rows.1 {
            let row = &mut self.bits[y * self.words..(y + 1) * self.words];
            for k in self.cols.0..self.cols.1 {
                let mut word = std::mem::take(&mut row[k]);
                while word != 0 {
                    out.push(y * self.width + 64 * k + word.trailing_zeros() as usize);
                    word &= word - 1;
                }
            }
        }
        (self.rows, self.cols) = (NONE, NONE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// In pixel order, each once, and nothing left for the next time.
    #[test]
    fn pixels_come_back_in_order_and_once() {
        let (w, h) = (131, 17);
        let mut cells = Cells::new(w, h);
        let mut out = vec![7];
        for round in 1..4 {
            let noted: Vec<usize> = (0..60 * round)
                .map(|i| i * i * 2654435761 % (w * h))
                .collect();
            noted.iter().for_each(|c| cells.add(c % w, c / w));
            cells.take(&mut out);
            let sorted: std::collections::BTreeSet<usize> = noted.into_iter().collect();
            assert_eq!(out, sorted.into_iter().collect::<Vec<_>>());
        }
        cells.take(&mut out);
        assert!(out.is_empty());
    }
}
