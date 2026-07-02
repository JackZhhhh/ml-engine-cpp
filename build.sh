#!/bin/bash
# build.sh — compiles any .cpp file in src/ along with the ONNX protobuf code

PROTOBUF_DIR=/opt/homebrew/Cellar/protobuf/35.1
ABSEIL_DIR=/opt/homebrew/Cellar/abseil/20260107.1

ABSL_LIBS="-labsl_die_if_null -labsl_flags_internal -labsl_flags_marshalling -labsl_flags_reflection -labsl_flags_private_handle_accessor -labsl_flags_commandlineflag -labsl_flags_commandlineflag_internal -labsl_flags_config -labsl_flags_program_name -labsl_log_initialize -labsl_raw_hash_set -labsl_hashtablez_sampler -labsl_random_distributions -labsl_random_seed_sequences -labsl_random_internal_entropy_pool -labsl_random_internal_randen -labsl_random_internal_randen_hwaes -labsl_random_internal_randen_hwaes_impl -labsl_random_internal_randen_slow -labsl_random_internal_platform -labsl_random_internal_seed_material -labsl_random_seed_gen_exception -labsl_statusor -labsl_status -labsl_cord -labsl_cordz_info -labsl_cord_internal -labsl_cordz_functions -labsl_exponential_biased -labsl_cordz_handle -labsl_crc_cord_state -labsl_crc32c -labsl_crc_internal -labsl_crc_cpu_detect -lutf8_validity -lutf8_range -labsl_log_internal_conditions -labsl_log_internal_check_op -labsl_leak_check -labsl_log_internal_message -labsl_examine_stack -labsl_log_internal_format -labsl_str_format_internal -labsl_log_internal_nullguard -labsl_log_internal_structured_proto -labsl_log_internal_log_sink_set -labsl_log_internal_globals -labsl_log_globals -labsl_vlog_config_internal -labsl_log_internal_fnmatch -labsl_log_sink -labsl_log_entry -labsl_log_internal_proto -labsl_synchronization -labsl_graphcycles_internal -labsl_kernel_timeout_internal -labsl_stacktrace -labsl_borrowed_fixup_buffer -labsl_hash -labsl_city -labsl_symbolize -labsl_debugging_internal -labsl_demangle_internal -labsl_demangle_rust -labsl_decode_rust_punycode -labsl_utf8_for_code_point -labsl_malloc_internal -labsl_tracing_internal -labsl_strerror -labsl_time -labsl_civil_time -labsl_time_zone -labsl_strings -labsl_strings_internal -labsl_int128 -labsl_base -labsl_spinlock_wait -labsl_throw_delegate -labsl_raw_logging_internal -labsl_log_severity"

if [ -z "$1" ]; then
  echo "Usage: ./build.sh src/yourfile.cpp"
  exit 1
fi

OUTNAME=$(basename "$1" .cpp)

g++ -std=c++17 -O3 \
  -Iinclude -Igenerated \
  -I$PROTOBUF_DIR/include -DPROTOBUF_USE_DLLS -I$ABSEIL_DIR/include \
  -Wno-float-conversion -Wno-implicit-float-conversion -Wno-implicit-int-float-conversion -Wno-unknown-warning-option -Wno-unused-command-line-argument -DNOMINMAX \
  "$1" generated/onnx.pb.cc \
  -L$PROTOBUF_DIR/lib -lprotobuf -L$ABSEIL_DIR/lib $ABSL_LIBS \
  -o "$OUTNAME"

if [ $? -eq 0 ]; then
  echo "Built: ./$OUTNAME"
fi