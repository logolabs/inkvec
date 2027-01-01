//! The systems of linear equations that come up: a few numbers at a time for one piece, and all of
//! a drawing's.

/// The six numbers of a cubic with its ends on two borders, or what goes with each.
pub(crate) type Six = [f64; 6];

/// Solve up to four equations, given with their right side as the last column.
pub(crate) fn gauss(s: &mut [[f64; 5]; 4], m: usize) -> Option<[f64; 4]> {
    for i in 0..m {
        let best = (i..m).max_by(|&a, &b| s[a][i].abs().total_cmp(&s[b][i].abs()))?;
        s.swap(i, best);
        if s[i][i].abs() < 1e-300 {
            return None;
        }
        let top = s[i];
        for row in &mut s[i + 1..m] {
            let f = row[i] / top[i];
            for (x, t) in row[i..=m].iter_mut().zip(&top[i..]) {
                *x -= f * t;
            }
        }
    }
    let mut out = [0.0; 4];
    for i in (0..m).rev() {
        let sum: f64 = (i + 1..m).map(|j| s[i][j] * out[j]).sum();
        out[i] = (s[i][m] - sum) / s[i][i];
    }
    Some(out)
}

/// The sum of the products.
pub(crate) fn dot(a: &Six, b: &Six) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The factor of six equations, by Cholesky's method; none if they do not say what each number is.
pub(crate) fn cholesky(n: &[Six; 6]) -> Option<[Six; 6]> {
    let mut l = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..=i {
            let mut s = n[i][j];
            for (a, b) in l[i][..j].iter().zip(&l[j][..j]) {
                s -= a * b;
            }
            if i == j {
                if s <= 1e-12 * n[i][i] {
                    return None;
                }
                l[i][i] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    Some(l)
}

/// The first half of the way back from a factor to the numbers.
pub(crate) fn forward(l: &[Six; 6], b: &Six) -> Six {
    let mut y = *b;
    for i in 0..6 {
        for k in 0..i {
            y[i] -= l[i][k] * y[k];
        }
        y[i] /= l[i][i];
    }
    y
}

/// And the second.
pub(crate) fn backward(l: &[Six; 6], b: &Six) -> Six {
    let mut y = *b;
    for i in (0..6).rev() {
        for (row, x) in l.iter().zip(y).skip(i + 1) {
            y[i] -= row[i] * x;
        }
        y[i] /= l[i][i];
    }
    y
}

/// The six numbers.
pub(crate) fn solve(l: &[Six; 6], b: &Six) -> Six {
    backward(l, &forward(l, b))
}

/// One equation.
pub(crate) struct Row {
    /// The unknowns, and how it answers to each.
    pub(crate) of: Vec<(usize, f64)>,
    /// How far off it is.
    pub(crate) off: f64,
    /// One over the square of its doubt.
    pub(crate) weight: f64,
}

/// The normal equations by Cholesky's method, keeping to the envelope of their matrix.
pub(crate) struct Factor {
    /// The first column of each row that is not nothing.
    from: Vec<usize>,
    rows: Vec<Vec<f64>>,
}

impl Factor {
    /// Nothing, if they do not say what each unknown is.
    pub(crate) fn new(rows: &[Row], n: usize, damp: f64) -> Option<Self> {
        let mut from: Vec<usize> = (0..n).collect();
        for r in rows {
            let Some(least) = r.of.iter().map(|x| x.0).min() else {
                continue;
            };
            for &(i, _) in &r.of {
                from[i] = from[i].min(least);
            }
        }
        let mut a: Vec<Vec<f64>> = (0..n).map(|i| vec![0.0; i - from[i] + 1]).collect();
        for r in rows {
            for &(i, v) in &r.of {
                let w = v * r.weight;
                for &(j, u) in &r.of {
                    if j <= i {
                        a[i][j - from[i]] += w * u;
                    }
                }
            }
        }
        for row in &mut a {
            let d = row.last_mut()?;
            *d += damp * *d + 1e-9;
        }
        for i in 0..n {
            let (head, tail) = a.split_at_mut(i);
            let row = &mut tail[0];
            for j in from[i]..i {
                let lo = from[i].max(from[j]);
                let mut s = row[j - from[i]];
                for k in lo..j {
                    s -= row[k - from[i]] * head[j][k - from[j]];
                }
                row[j - from[i]] = s / head[j][j - from[j]];
            }
            let d = i - from[i];
            let s = row[d] - row[..d].iter().map(|x| x * x).sum::<f64>();
            if s <= 0.0 {
                return None;
            }
            row[d] = s.sqrt();
        }
        Some(Self { from, rows: a })
    }

    /// The step that meets these equations, by what the ones factored say of its price.
    pub(crate) fn step(&self, rows: &[Row]) -> Vec<f64> {
        let mut g = vec![0.0; self.rows.len()];
        for r in rows {
            for &(i, v) in &r.of {
                g[i] += v * r.weight * r.off;
            }
        }
        self.solve(&mut g);
        g
    }

    /// The covariance of three sums of the unknowns.
    pub(crate) fn spread(&self, of: [Vec<(usize, f64)>; 3]) -> [[f64; 3]; 3] {
        let half = of.clone().map(|of| {
            let mut e = vec![0.0; self.rows.len()];
            of.iter().for_each(|&(i, w)| e[i] += w);
            self.solve(&mut e);
            e
        });
        let mut out = [[0.0; 3]; 3];
        for (a, half) in half.iter().enumerate() {
            for (b, of) in of.iter().enumerate() {
                out[a][b] = of.iter().map(|&(i, w)| w * half[i]).sum();
            }
        }
        out
    }

    /// What the unknowns are for this right-hand side, in its place.
    fn solve(&self, g: &mut [f64]) {
        let (from, a) = (&self.from, &self.rows);
        for i in 0..g.len() {
            let mut s = g[i];
            for k in from[i]..i {
                s -= a[i][k - from[i]] * g[k];
            }
            g[i] = s / a[i][i - from[i]];
        }
        for i in (0..g.len()).rev() {
            g[i] /= a[i][i - from[i]];
            let x = g[i];
            for k in from[i]..i {
                g[k] -= a[i][k - from[i]] * x;
            }
        }
    }
}
