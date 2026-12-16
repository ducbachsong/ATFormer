# The tokens of dictionary.json

Every token of `configs/dictionary.json`. A row of `attention_output_8bit_baseline` has 68 tokens: the kernel, 12 knobs
and 55 fields.

A token is **shown** or **hidden**:

- **Shown**: the model reads its value.
- **Hidden**: it goes in as its hidden token, which says only which knob or field it is.

Which tokens are hidden changes from row to row:

- **Never hidden:** the kernel and the shape, `m`, `n` and `k`.
- **Pretraining:** each row draws two chances, each from 0% to 100%. One hides each of the other knobs at random, and
  the other hides each field. The model learns to fill in the hidden knobs.
- **GRPO:** each group hides a random share of its knobs and every field. The model fills the knobs in, and the
  settings are timed.
- **Validation:** every knob but `m`, `n` and `k` is hidden, and so is every field. The model fills in every knob.

Only a hidden knob has a loss. The model never fills in a field.

A field with no value, such as a crashed setting's profile, also goes in as its hidden token.

## Never hidden

### The kernel

Which kernel the row is about.

- `qkv_8bit_baseline`, `qkv_input_grad_8bit_baseline`, `qkv_weight_grad_8bit_baseline`
- `attention_output_8bit_baseline`, `attention_output_input_grad_8bit_baseline`,
  `attention_output_weight_grad_8bit_baseline`
- `mlp_up_8bit_baseline`, `mlp_up_input_grad_8bit_baseline`, `mlp_up_weight_grad_8bit_baseline`
- `mlp_down_8bit_baseline`, `mlp_down_input_grad_8bit_baseline`, `mlp_down_weight_grad_8bit_baseline`
- `head_8bit_baseline`, `head_input_grad_8bit_baseline`, `head_weight_grad_8bit_baseline`

### The shape

- `m`: the product's rows.
- `n`: the product's columns.
- `k`: the length of each sum.

## Knobs the model fills in

Each has a hidden token and one token for each value. A row holds only its own kernel's knobs.

- `row_groups` (1, 2): warpgroups doing the math in a block, 64 rows of the tile each.
- `columns` (64, 128, 256): a tile's columns.
- `stages` (1, 2, 3, 4): sets of tiles in shared memory, loaded ahead.
- `cluster` (1, 2): blocks that share each loaded tile.
- `producer_registers` (24, 32, 48, 96, 168): registers per thread for the warpgroup that loads tiles.
- `in_flight` (0, 1, 2, 3): steps of tensor core work left running while the threads go on.
- `promotion_steps` (0, 1, 2, 4, 8, 16, 32): steps added up on the tensor cores before moving into float registers.
- `block_rows_per_group` (1, 4, 16, 32, 64, 128, 256): the order blocks walk the tiles in.
- `blocks` (0, 64, 128, 256, 512, 1024, 2048, 4096): blocks launched; 0 is as many as the GPU runs at once.
- `pingpong` (0, 1), `mlp_up` only: the two math warpgroups share a tile (0) or take turns on their own (1).
- `splits` (0, 1), weight gradients only: blocks a tile's sum is split across; 0 lets the kernel choose.
- `splits_sum_threads_per_block` (256), weight gradients only: threads per block of the kernel that adds the splits.
- `staged_rows` (32, 64), weight gradients only: rows stored in one round when the sum is split.
- `staged_row_padding` (4, 8, 16), weight gradients only: floats added to each staged row against bank conflicts.

## Fields known before a run

Each category has a hidden token and one token for each value. Each number has a hidden token and a token that goes in
with its value.

### Categories

- `occupancy_limit` (`registers`, `shared_memory`, `threads`, `blocks`): what limits the blocks an SM runs at once,
  from Nsight.
- `roofline_bound` (`compute`, `memory`): whether the tensor cores or the memory limit the product, from m n k.

### From the build (ptxas)

- `registers_per_thread`: registers each thread uses.
- `spill_store_bytes`: bytes each thread writes to local memory when out of registers.
- `spill_load_bytes`: bytes each thread reads back from there.
- `local_memory_bytes_per_thread`: each thread's stack.
- `static_shared_bytes_per_block`: shared memory declared in the code.

### From the launch (Nsight)

- `blocks_per_sm`: blocks one SM runs at once.
- `blocks_at_once`: blocks the whole GPU runs at once.
- `active_warps_per_sm`: the most warps an SM holds for this launch.
- `theoretical_occupancy_percent`: the same, as a percent of the SM's maximum.
- `launched_blocks`: blocks launched.
- `waves`: how many times the GPU fills up with blocks.
- `last_wave_full_percent`: how full the last wave is.
- `dynamic_shared_bytes_per_block`: shared memory given at launch.

### Worked out

- `flops`: 2 × m × n × k.
- `minimum_bytes`: the fewest bytes the product must move.
- `arithmetic_intensity`: `flops` ÷ `minimum_bytes`.
- `shared_bytes_per_block`: static + dynamic shared memory.

### The GPU

- `sm_count`: the SMs.
- `l2_megabytes`: the L2 cache's size.
- `peak_sm_clock_mhz`: the SM clock's top speed.
- `peak_fp8_tflops`: the FP8 peak at that clock.
- `peak_bandwidth_gigabytes_per_second`: the memory's peak bandwidth.
- `driver_version`: the driver's CUDA version.
- `cuda_version`: the CUDA runtime's version.

## Fields known only after a run

### How the run ended

- `status` (`ran`, `compile_failed`, `launch_failed`, `crashed`): how the run ended.
- `throttle_reason` (`none`, `idle`, `applications_clocks`, `software_power_cap`, `hardware_slowdown`, `sync_boost`,
  `software_thermal`, `hardware_thermal`, `hardware_power_brake`): why the GPU slowed its clocks, from NVML.

### The speed

- `milliseconds`: the setting's time.
- `tflops`: the setting's speed.

### The GPU after the run (NVML)

- `sm_clock_mhz`: the SM clock.
- `memory_clock_mhz`: the memory clock.
- `power_watts`: the power drawn.
- `power_cap_watts`: the power limit.
- `temperature_celsius`: the temperature.

### The profile (Nsight)

- `dram_read_bytes`: bytes read from memory.
- `dram_write_bytes`: bytes written to memory.
- `dram_bandwidth_percent`: how busy the memory was.
- `l2_hit_rate_percent`: how often L2 had the data.
- `l1_throughput_percent`: how busy the L1 cache was.
- `shared_throughput_percent`: how busy shared memory was.
- `shared_bank_conflicts`: threads waiting on the same shared memory bank.
- `tensor_core_utilization_percent`: how busy the tensor cores were.
- `achieved_occupancy_percent`: warps really active on an SM.
- `stall_long_scoreboard_percent`: warps waiting for memory.
- `stall_short_scoreboard_percent`: warps waiting for shared memory.
- `stall_barrier_percent`: warps waiting at a barrier.
- `stall_math_pipe_throttle_percent`: warps waiting for a busy math unit.
- `stall_mio_throttle_percent`: warps waiting for a full memory queue.
- `stall_wait_percent`: warps waiting a fixed number of cycles.
- `local_memory_bytes`: bytes moved in local memory.
- `instructions_executed`: instructions run.
- `ipc`: instructions per cycle on an SM.
- `compute_speed_of_light_percent`: how close the SMs came to their peak.
- `memory_speed_of_light_percent`: how close the memory came to its peak.
