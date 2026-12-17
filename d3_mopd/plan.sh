# Read the immutable PBS-to-training assignment generated under the writer lease.
d3_exports=$(python3 -B -m d3_mopd.plan exports)
eval "$d3_exports"
unset d3_exports
