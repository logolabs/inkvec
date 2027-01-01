//! The paint order of faces side by side.
//!
//! Faces side by side can be painted in any order: they do not overlap, so the picture is the
//! same. What each costs to write is not. A face can only be completed behind what is painted
//! over it ([`super`]), so of two neighbours one gets to be whole and the other is cut to
//! it. Larger first, the order they come in, is right for a small shape on a large one and
//! has nothing to say about hair and a face.
//!
//! What face `f` costs depends only on which of the faces near it are painted over it, so
//! the whole costs `Σ_f c_f(A_f)` (`docs/theory/chain-representation.md`, R4.3), and an order
//! is changed one pair of touching neighbours at a time: one is moved just past the other, and
//! the move stays when the sum falls. Only faces between the two can have changed cover, so
//! only they are looked at, and a face looked at once under the same cover is not completed
//! again ([`super::Stage::drawn`]).

use std::collections::BTreeSet;

use rayon::prelude::*;

/// Rounds over the touching pairs, at most; the last finds nothing to move on nearly every
/// drawing.
const ROUNDS: usize = 3;

/// What a move has to save, in numbers ([`super::score`]): less is the rounding of a corner.
const LEAST: f64 = 0.1;

/// The faces as they are painted: `lists[p]` holds what is nested directly in face `p` and the
/// last list what is nested in none, each back to front, faces written as one element together.
#[derive(Clone, Debug)]
pub(crate) struct Tree {
    pub(crate) lists: Vec<Vec<Vec<usize>>>,
    /// Per face, whether it is ground: it stays below what it is below, and nothing is moved
    /// under it. Otherwise a black shape that comes to the frame is a black rectangle under a
    /// page with the shape cut out of it, in as few numbers and the same pixels.
    pub(crate) ground: Vec<bool>,
}

impl Tree {
    /// The place of every face in the paint order; `None` for one that is not painted. The
    /// members of an element share theirs, and what is nested in them follows.
    pub(crate) fn ranks(&self) -> Vec<Option<usize>> {
        let top = self.lists.len().saturating_sub(1);
        let mut ranks = vec![None; top];
        let mut next = 0;
        let mut open: Vec<(usize, usize)> = vec![(top, 0)];
        while let Some((list, i)) = open.pop() {
            let Some(unit) = self.lists.get(list).and_then(|l| l.get(i)) else {
                continue;
            };
            open.push((list, i + 1));
            for &f in unit {
                ranks[f] = Some(next);
            }
            next += 1;
            open.extend(unit.iter().rev().map(|&f| (f, 0)));
        }
        ranks
    }

    /// Element `i` of a list, and all that is nested in it.
    fn within(&self, list: usize, i: usize) -> Vec<usize> {
        let mut out = self.lists[list][i].clone();
        let mut at = 0;
        while at < out.len() {
            out.extend(self.lists[out[at]].iter().flatten());
            at += 1;
        }
        out
    }

    /// The list and the element each face is in.
    fn place(&self, f: usize) -> Option<(usize, usize)> {
        self.lists.iter().enumerate().find_map(|(l, units)| {
            let i = units.iter().position(|u| u.contains(&f))?;
            Some((l, i))
        })
    }
}

/// Which faces a completion can go under.
pub(crate) struct Around {
    /// Per face, the opaque faces whose box comes within reach of a completion of it.
    pub(crate) near: Vec<Vec<usize>>,
    /// Per face, those of them it meets; the strokes, which are over everything, are the face
    /// after the last.
    pub(crate) meets: Vec<Vec<usize>>,
}

impl Around {
    /// The faces for which `over` holds that a completion of `f` can go under: those it comes
    /// to without leaving them. The others are cover it cannot reach. Where it comes to a
    /// stroke, all that are near.
    pub(crate) fn cover(&self, f: usize, over: impl Fn(usize) -> bool) -> Vec<usize> {
        let strokes = self.meets.len();
        let near = &self.near[f];
        let mut out: Vec<usize> = Vec::new();
        let mut at = f;
        for next in 0.. {
            for &g in &self.meets[at] {
                if g == strokes {
                    return near.iter().copied().filter(|&g| over(g)).collect();
                }
                if g != f && near.contains(&g) && !out.contains(&g) && over(g) {
                    out.push(g);
                }
            }
            match out.get(next) {
                Some(&g) => at = g,
                None => break,
            }
        }
        out.sort_unstable();
        out
    }

    /// [`Around::cover`] of `f` in a paint order.
    pub(crate) fn above(&self, f: usize, ranks: &[Option<usize>]) -> Vec<usize> {
        self.cover(f, |g| ranks[g] > ranks[f])
    }

    /// The most that can come to be over each face: all it can go under but for what it is
    /// nested in.
    fn most(&self, tree: &Tree) -> Vec<Vec<usize>> {
        let of = |f: usize| {
            let mut within = Vec::new();
            let mut at = tree.place(f);
            while let Some((list, _)) = at {
                within.push(list);
                at = tree.place(list);
            }
            self.cover(f, |g| !within.contains(&g))
        };
        (0..self.near.len()).map(of).collect()
    }
}

/// What a face costs under the faces above it.
pub(crate) type Cost<'a> = &'a (dyn Fn(usize, &[usize]) -> f64 + Sync);

/// One element moved just past another of its list.
#[derive(Clone, Copy)]
struct Move {
    list: usize,
    /// The first and the last of the elements it passes and itself, by place in the list.
    lo: usize,
    hi: usize,
    /// Whether it is the first, painted later, or the last, painted earlier.
    raise: bool,
}

impl Move {
    /// The faces it changes the place of, and every face's place after it.
    fn ranks(&self, tree: &Tree, ranks: &[Option<usize>]) -> (Vec<usize>, Vec<Option<usize>>) {
        let mut units: Vec<Vec<usize>> = (self.lo..=self.hi)
            .map(|i| tree.within(self.list, i))
            .collect();
        if !self.raise {
            units.reverse();
        }
        // An element and what is in it take places in a row, so passing it is their number.
        let places = |faces: &[usize]| {
            let of = || faces.iter().filter_map(|&f| ranks[f]);
            of().max().zip(of().min()).map_or(0, |(b, a)| b - a + 1)
        };
        let own = places(&units[0]);
        let passed: usize = units[1..].iter().map(|u| places(u)).sum();
        let mut new = ranks.to_vec();
        for (k, unit) in units.iter().enumerate() {
            for &f in unit {
                let later = self.raise == (k == 0);
                let by = if k == 0 { passed } else { own };
                new[f] = new[f].map(|r| if later { r + by } else { r - by });
            }
        }
        (units.concat(), new)
    }

    fn apply(&self, tree: &mut Tree) {
        let units = &mut tree.lists[self.list][self.lo..=self.hi];
        match self.raise {
            true => units.rotate_left(1),
            false => units.rotate_right(1),
        }
    }
}

/// Whether the faces `passed` are cheaper by more than [`LEAST`] under the second of two
/// paint orders than under the first.
///
/// More cover never makes a face dearer, near enough: the shapes it can be drawn as only grow.
/// So a face that gained cover saves at most what it would under the `most` it can have, and
/// one that lost some saves nothing. The sum starts from those bounds, and a move is given up
/// as soon as it cannot pay, most of them before a face is completed anew.
fn saves(
    passed: &[usize],
    (old, new): (&[Option<usize>], &[Option<usize>]),
    (around, most): (&Around, &[Vec<usize>]),
    cost: Cost,
) -> bool {
    let mut left = 0.0;
    let mut changed: Vec<(f64, usize, f64, Vec<usize>)> = Vec::new();
    for &f in passed {
        let same = |&g: &usize| (old[g] > old[f]) == (new[g] > new[f]);
        if around.near[f].iter().all(same) {
            continue;
        }
        let (was, is) = (around.above(f, old), around.above(f, new));
        if was != is {
            let before = cost(f, &was);
            let bound = match is.len() > was.len() {
                true => (before - cost(f, &most[f])).max(0.0),
                false => 0.0,
            };
            left += bound;
            changed.push((bound, f, before, is));
        }
    }
    // The highest bounds first: they come down the furthest.
    changed.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (bound, f, before, is) in changed {
        if left <= LEAST {
            return false;
        }
        left += before - cost(f, &is) - bound;
    }
    left > LEAST
}

/// The moves to try, as (list, one element, the other, whether the lower one goes up): both
/// ways for every two elements of a list with faces that meet. An element goes by its first
/// face, since its place in the list changes.
fn tries(tree: &Tree, meets: &[Vec<usize>]) -> Vec<(usize, usize, usize, bool)> {
    let mut pairs = BTreeSet::new();
    for (a, with) in meets.iter().enumerate() {
        for &b in with {
            if let (Some((la, i)), Some((lb, j))) = (tree.place(a), tree.place(b)) {
                if la == lb && i != j {
                    pairs.insert((la, tree.lists[la][i.min(j)][0], tree.lists[la][i.max(j)][0]));
                }
            }
        }
    }
    let ways = |(list, a, b)| [true, false].map(|raise| (list, a, b, raise));
    pairs.into_iter().flat_map(ways).collect()
}

/// Moves faces past the neighbours they touch while that makes the whole cheaper, where
/// `cost(f, above)` is what `f` costs under those `above` it. Whether anything moved.
///
/// Most moves do not pay, and one that does not leaves the order as it was. So a few are
/// tried at once from the same order, and the first that pays is made and the rest tried
/// again: what one after another would come to, on any number of threads.
///
/// The search ends with what it has found when it has looked at more than [`LOOKS`].
pub(crate) fn settle(tree: &mut Tree, around: &Around, cost: Cost) -> bool {
    settle_within(LOOKS, tree, around, cost)
}

fn settle_within(looks: usize, tree: &mut Tree, around: &Around, cost: Cost) -> bool {
    let most = around.most(tree);
    let tries = tries(tree, &around.meets);
    let mut ranks = tree.ranks();
    let mut moved = false;
    let mut looked = 0;
    'rounds: for _ in 0..ROUNDS {
        let mut again = false;
        let mut done = 0;
        while done < tries.len() {
            let batch = &tries[done..tries.len().min(done + AT_ONCE)];
            let beside = |&(list, a, b, _): &(usize, usize, usize, bool)| -> usize {
                let units = &tree.lists[list];
                let at = |f: usize| units.iter().position(|u| u[0] == f);
                let (Some(i), Some(j)) = (at(a), at(b)) else {
                    return 0;
                };
                let faces = units[i.min(j)..=i.max(j)].iter().flatten();
                faces.map(|&f| around.near[f].len()).sum()
            };
            looked += batch.iter().map(beside).sum::<usize>();
            if looked > looks {
                break 'rounds;
            }
            let paid = batch.par_iter().enumerate().find_map_first(|(k, &t)| {
                let (list, a, b, raise) = t;
                let at = |f: usize| tree.lists[list].iter().position(|u| u[0] == f);
                let (i, j) = (at(a)?, at(b)?);
                let (lo, hi) = (i.min(j), i.max(j));
                // Next to each other, raising one is lowering the other.
                if !raise && hi == lo + 1 {
                    return None;
                }
                let grounded = |u: &Vec<usize>| u.iter().any(|&f| tree.ground[f]);
                if tree.lists[list][lo..=hi].iter().any(grounded) {
                    return None;
                }
                let step = Move {
                    list,
                    lo,
                    hi,
                    raise,
                };
                let (passed, new) = step.ranks(tree, &ranks);
                saves(&passed, (&ranks, &new), (around, &most), cost).then_some((k, step, new))
            });
            match paid {
                Some((k, step, new)) => {
                    step.apply(tree);
                    (ranks, again, moved) = (new, true, true);
                    done += k + 1;
                }
                None => done += batch.len(),
            }
        }
        if !again {
            break;
        }
    }
    moved
}

/// How much may be looked at before the search ends with what it has found: over all the moves
/// tried, the faces near each face that is passed. The most that one of the gate's icons takes is
/// 400,000 (`noto-emoji/emoji_u1f6c0_1f3ff` as a JPEG); a logo of 7,000 specks took 200 million, and
/// most of a minute.
const LOOKS: usize = 8_000_000;

/// How many moves are tried at once.
const AT_ONCE: usize = 32;

#[cfg(test)]
mod tests {
    use super::*;

    /// One list of faces at the top and nothing nested.
    fn flat(order: &[usize]) -> Tree {
        let mut lists = vec![Vec::new(); order.len()];
        lists.push(order.iter().map(|&f| vec![f]).collect());
        let n = lists.len() - 1;
        Tree {
            lists,
            ground: vec![false; n],
        }
    }

    /// Three faces, each touching both others.
    fn all_touch() -> Around {
        let others = vec![vec![1, 2], vec![0, 2], vec![0, 1]];
        Around {
            near: others.clone(),
            meets: others,
        }
    }

    #[test]
    fn cover_past_a_gap_is_not_reached() {
        // 0 meets 1, which meets 2; 3 is as near and meets none of them.
        let around = Around {
            near: vec![vec![1, 2, 3], vec![0, 2, 3], vec![0, 1, 3], vec![0, 1, 2]],
            meets: vec![vec![1], vec![0, 2], vec![1], vec![]],
        };
        assert_eq!(around.cover(0, |_| true), [1, 2]);
        assert_eq!(around.cover(0, |g| g != 1), []);
    }

    #[test]
    fn what_is_nested_is_painted_after_its_face_and_before_the_next() {
        // 0 holds 2, which holds 3; 1 and 4 are written as one element beside it.
        let mut tree = flat(&[0, 1, 2, 3, 4]);
        tree.lists[5] = vec![vec![0], vec![1, 4]];
        tree.lists[0] = vec![vec![2]];
        tree.lists[2] = vec![vec![3]];
        let want = [Some(0), Some(3), Some(1), Some(2), Some(3)];
        assert_eq!(tree.ranks(), want);
        assert_eq!(tree.within(5, 0), [0, 2, 3]);
        // The first past the other, or the last before it, comes to the same places.
        for raise in [true, false] {
            let (list, lo, hi) = (5, 0, 1);
            let step = Move {
                list,
                lo,
                hi,
                raise,
            };
            let mut then = tree.clone();
            step.apply(&mut then);
            assert_eq!(step.ranks(&tree, &tree.ranks()).1, then.ranks());
        }
    }

    #[test]
    fn a_face_goes_under_the_neighbour_it_is_whole_behind() {
        // Face 1 saves ten numbers behind face 0, which saves two behind it; 2 touches both
        // and does not care.
        let mut tree = flat(&[0, 2, 1]);
        let around = all_touch();
        let cost = |f: usize, above: &[usize]| match (f, above) {
            (0, a) if a.contains(&1) => 18.0,
            (1, a) if a.contains(&0) => 10.0,
            _ => 20.0,
        };
        assert!(settle(&mut tree, &around, &cost));
        let ranks = tree.ranks();
        assert!(ranks[0] > ranks[1], "{ranks:?}");
        assert!(!settle(&mut tree, &around, &cost), "settled");
    }

    #[test]
    fn what_a_face_is_nested_in_is_never_taken_to_cover_it() {
        // 0 and 1 lie on 2, the page. Under the page nothing of a face shows, so nothing of
        // it is saved; behind its neighbour 0 is ten numbers cheaper.
        let mut tree = flat(&[0, 1, 2]);
        tree.lists = vec![vec![], vec![], vec![vec![1], vec![0]], vec![vec![2]]];
        let around = all_touch();
        let cost = |f: usize, above: &[usize]| match (f, above) {
            (0, [1]) => 10.0,
            _ => 20.0,
        };
        let mut grounded = tree.clone();
        assert!(settle(&mut tree, &around, &cost));
        assert_eq!(tree.lists[2], [[0], [1]]);
        // Nothing goes under the ground.
        grounded.ground[1] = true;
        assert!(!settle(&mut grounded, &around, &cost));
    }

    #[test]
    fn a_heap_of_faces_is_given_up_on() {
        // Every one of 60 touches every other: 3,540 moves, 20 faces to look at for each.
        let (n, looks) = (60, 100_000);
        let others = |f: usize| (0..n).filter(|&g| g != f).collect::<Vec<_>>();
        let near: Vec<Vec<usize>> = (0..n).map(others).collect();
        let around = Around {
            meets: near.clone(),
            near,
        };
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let cost = |_: usize, _: &[usize]| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            1.0
        };
        let mut tree = flat(&(0..n).collect::<Vec<_>>());
        assert!(!settle_within(looks, &mut tree, &around, &cost));
        let calls = calls.into_inner();
        assert!(calls <= 3 * looks / (n - 1), "{calls} faces were completed");
    }

    #[test]
    fn an_order_nothing_improves_is_left_as_it_is() {
        let mut tree = flat(&[0, 1, 2]);
        let around = all_touch();
        assert!(!settle(&mut tree, &around, &|_, _| 7.0));
        assert_eq!(tree.lists[3], [[0], [1], [2]]);
    }
}
