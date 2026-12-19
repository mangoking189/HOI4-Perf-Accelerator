# Runtime hot-path optimization wave

This wave adds code-level changes to two existing hot paths:
`hoi4_threadpool.cpp` (worker scheduling) and `hoi4_sim_accel.cpp`
(naval-supply region rebuilding). These are implemented in the runtime path;
they are not additional INI toggles or placeholder hooks.

## Worker scheduling

1. Cache each worker's task-manager pointer in thread-local state.
2. Cache its priority classification and lane index.
3. Cache the selected lane pointer.
4. Cache the worker-local queue pointer.
5. Cache the lane's global queue pointer and its header slot.
6. Cache the task stop-state pointer.
7. Cache the lane active-run counter pointer.
8. Cache local and global queue head/tail pointers.
9. Revalidate the manager pointer before using the cached view.
10. Revalidate the global queue header and rebuild the view if it moves.
11. Build the view at worker entry when that hook is available; lazily build it on
    first TryPop for non-hybrid CPUs where the affinity hook is not installed.
12. Prefetch both local queue counter cache lines before reading local work.
13. Only prefetch/probe the global queue after the local queue misses.
14. Replace the usual two full worker-slot scans with one scan plus a bounded
    list of fallback candidates.
15. Keep the old two-pass implementation for lane sizes outside the verified
    256-slot bound rather than truncating an unfamiliar layout.
16. Prefetch upcoming worker-state cache lines during bounded wake scans.
17. Prefetch upcoming slots while checking for sleeping workers.
18. Prefetch upcoming slots in the mode-0 wake path.
19. Prefetch upcoming slots in cascade wake selection.
20. Prefetch queue control lines before the cascade backlog-depth check.
21. Use a longer pause-poll batch while the hourly simulation is active and a
    shorter batch while idle, checking task completion inside the batch.
22. Batch WAITPKG scheduler yields to one yield per four bounded wait intervals.
23. Poll with PAUSE before the long-wait fallback yields on CPUs without WAITPKG.

## Naval-supply region rebuild

24. Replace the per-call `seen_reg` zero-fill with a 16-bit generation-stamp
    array.
25. Replace the per-call `queued_avoid` zero-fill with a separate generation
    stamp array.
26. Keep the marker epoch thread-local and advance it once per rebuild.
27. Handle 16-bit epoch wrap by clearing both marker arrays once, then restarting
    at epoch 1. This preserves correctness rather than allowing stale marks.
28. Reserve the work queue from the known region count.
29. Reserve the avoid-seed queue from the known region count.
30. Reserve collected port records from the known task-node count.
31. Reserve port-node records from the known task-node count.
32. Reserve ally records from the known diplomacy relation count.
33. Prefetch sequential task-node records while collecting ports.
34. Prefetch upcoming adjacency pointer entries in the naval-zone BFS.
35. Prefetch upcoming adjacency pointer entries in the avoid-zone traversal.
36. Prefetch the diplomacy relation-pointer array while collecting allies.
37. Prefetch the task object immediately after a successful local/global queue pop, overlapping its cache fill with scheduler accounting and worker wake work.
38. Remove the per-call zero-initialization of the bounded wake fallback array and store 0–255 slot indices in bytes; only the populated prefix is read.

The actual `zone_id` and `avoid_zone` result arrays remain initialized to
`-1`, because they are passed to the existing scatter-diff implementation and
consumed as complete region maps. Only private scratch flags use epochs.

## Verification

The offline suite now includes tests for worker-context lane/priority mapping,
invalid priorities, generation-marker separation, and epoch wrap. Existing
bounded-wake ordering tests continue to exercise the one-pass wake implementation.

This code has not been built with the repository's Windows/MSVC toolchain in
this environment. The PR should remain a draft until the Windows build, offline
parity suite, and DLL audits complete. These changes have not been live-tested
inside a HOI4 campaign; no tick-speed percentage is claimed.
