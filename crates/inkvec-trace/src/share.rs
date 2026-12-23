//! When a loop is worth sharing between threads.
//!
//! The pipeline runs on a thread outside rayon's pool, so a parallel section is a handover:
//! the work is queued, a sleeping worker is woken, and the pipeline sleeps until the last
//! piece is done. On an idle machine that costs little. On a full one, for a process of low
//! priority, every wake waits its turn behind whatever else runs, and small icons whose
//! trace had hundreds of short parallel sections took four to eight times as long as with
//! few. So a section is shared only when its work, judged from its size, is worth the wait;
//! the answer never changes the result, only who computes it.
//!
//! The time an item takes is a constant at each call, measured on one thread of a Ryzen 7
//! 5800X (release build, the bench's 512 and 2048 px rasters). It has to be
//! right within a factor of two or so, not exact.

use rayon::prelude::*;

/// Least work worth sharing, ns of one thread's time.
///
/// Measured at 1, 2, 4, 8 and 20 ms on three small icons at 512 px, with the machine full
/// and the trace below normal priority: 2 ms was fastest in each of three rounds.
pub const WORTH_NS: u64 = 2_000_000;

/// Least work handed to a thread at a time by [`map`], ns.
const TASK_NS: u64 = 50_000;

/// Whether a section of `n` items, each taking one thread about `item_ns` nanoseconds, is
/// worth sharing.
pub fn worth(n: usize, item_ns: u64) -> bool {
    ((n as u64).saturating_mul(item_ns) >= WORTH_NS || forced::get())
        && rayon::current_num_threads() > 1
}

/// `f(0), f(1), ..., f(n - 1)`, in that order, each taking about `item_ns` nanoseconds:
/// shared between threads when that is [`worth`] it.
pub fn map<T: Send>(n: usize, item_ns: u64, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if !worth(n, item_ns) {
        return (0..n).map(f).collect();
    }
    (0..n)
        .into_par_iter()
        .with_min_len((TASK_NS / item_ns.max(1)).max(1) as usize)
        .map(&f)
        .collect()
}

/// Run `f` with every section it starts from this thread shared, however small. For tests
/// that hold the shared road to the bits of the plain loop on inputs of a sensible size.
#[doc(hidden)]
pub fn always<R>(f: impl FnOnce() -> R) -> R {
    forced::within(f)
}

/// The switch behind [`always`], one per thread.
mod forced {
    use std::cell::Cell;

    thread_local! {
        static FORCED: Cell<bool> = const { Cell::new(false) };
    }

    pub(super) fn get() -> bool {
        FORCED.get()
    }

    pub(super) fn within<R>(f: impl FnOnce() -> R) -> R {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                FORCED.set(self.0);
            }
        }
        let _restore = Restore(FORCED.replace(true));
        f()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::Mutex;

    fn pool(threads: usize) -> rayon::ThreadPool {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        pool.build().expect("a pool")
    }

    #[test]
    fn only_a_section_that_is_long_enough_is_shared() {
        pool(4).install(|| {
            assert!(!worth(1, WORTH_NS - 1));
            assert!(worth(2, WORTH_NS / 2));
            assert!(always(|| worth(1, 0)));
            assert!(!worth(1, 0), "the switch is put back");
        });
        pool(1).install(|| assert!(!worth(usize::MAX, 7) && !always(|| worth(1, 0))));
    }

    #[test]
    fn a_short_map_stays_on_its_thread_and_a_long_one_keeps_its_order() {
        let seen = Mutex::new(HashSet::new());
        let f = |i: usize| {
            seen.lock()
                .expect("a set")
                .insert(std::thread::current().id());
            3 * i + 1
        };
        let want: Vec<usize> = (0..5000).map(|i| 3 * i + 1).collect();
        pool(8).install(|| {
            assert_eq!(map(5000, 1, f), want);
            assert_eq!(seen.lock().expect("a set").len(), 1);
            assert_eq!(map(5000, WORTH_NS, f), want);
            assert_eq!(always(|| map(5000, 0, f)), want);
            assert!(always(|| map(0, 0, f)).is_empty());
        });
    }
}
