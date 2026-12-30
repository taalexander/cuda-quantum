# HSB patches

[`cudaq_realtime_build_hsb`](../../scripts/deps_common.sh) applies the
`*.patch` files here in name order to each fresh Holoscan Sensor Bridge
clone. Rebuild HSB or the image that contains it after changing a patch.

On the pinned HSB ref (`EA_CUDAQ_10_26`), the GPU receiver can read a stale
slot index when the completion queue wraps. The receiver then marks an old
slot ready, the dispatcher keeps waiting for the new request, and the caller
times out.

The [receiver patch](0001-gpu-roce-read-slot-index-at-system-scope.patch)
reads the slot index with a relaxed system-scope load. In DOCA 3.4,
`doca_gpu_dev_verbs_poll_one_cq_at` issues an acquire fence on success,
ordering the load after the completion poll.

Remove this patch when the pinned HSB receiver reads the slot index at system
scope.
