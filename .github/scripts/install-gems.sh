#!/usr/bin/env bash
#
# Install the bundle for CI.
#
# numo-narray 0.9.2.1 is the final release of the gem. It predates the GCC 14/15
# switch that turns legacy C constructs into hard errors (its ndloop.c assigns
# `void (*)()` to `void (*)(void)` and calls it with arguments, which C23 rejects),
# so the buffer fast path only compiles with the C dialect pinned below C23.
#
# Pinning the dialect is not enough on its own though. ruby/internal/config.h of a
# ruby built by a C23 compiler records that `bool` is a keyword (HAVE__BOOL, and no
# HAVE_STDBOOL_H), so ruby/internal/stdbool.h takes its "the compiler gives us bool
# for free" branch. Compile that same ruby's headers with -std=gnu17 and `bool` is
# not a keyword any more: every ruby header that uses it fails with
# `unknown type name 'bool'`. -DHAVE_STDBOOL_H=1 sends the shim down the
# `#include <stdbool.h>` path instead, which is what a pre-C23 dialect needs.
# That combination is numo-cflags.gcc.
#
# Three mkmf/bundler details are worth knowing before editing the recipes below:
#
#   * `--with-cppflags=` appends to $CPPFLAGS, which rides on the same compile
#     command as $CFLAGS, so a dialect can be set without discarding anything.
#   * `--with-cflags=` *replaces* $CFLAGS, silently dropping ruby's own cflags
#     (-fPIC, -O2, the hardening flags). Kept only as a fallback for old mkmfs.
#   * Bundler splits `build.<gem>` values on whitespace and mkmf ignores bare
#     `-W...` arguments, so a multi-flag value silently ships only its first token.
#     Anything that needs more than one flag goes through a gcc response file,
#     which the driver expands and which therefore survives as a single token.
#
# If no recipe compiles, the numo group is dropped and the suite runs against the
# pure ruby evaluator (the evaluator degrades gracefully when numo/narray is
# absent). That is annotated loudly rather than swallowed, because a numo-less run
# silently skips the tape-gradient specs.
set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

recipes=(
  "--with-cppflags=-std=gnu17"
  "--with-cppflags=@${here}/numo-cflags.gcc"
  "--with-cflags=-std=gnu17"
  ""
)

report() {
  echo "$1"
  echo "$1" >>"${GITHUB_STEP_SUMMARY:-/dev/null}"
}

set_build_args() {
  if [ -n "$1" ]; then
    bundle config set --local build.numo-narray "$1"
  else
    bundle config unset build.numo-narray >/dev/null 2>&1 || true
  fi
}

# mkmf.log holds the exact compiler command and its diagnostic. mkmf reports every
# toolchain-level failure as "The compiler failed to generate an executable file.
# You have to install development tools first." (have_devel? probes the compiler
# before the first real check), so the log is the only way to tell a rejected
# command line option apart from a genuinely missing compiler.
dump_mkmf_log() {
  local dir log
  dir="$(gem env gemdir 2>/dev/null || true)"
  [ -n "$dir" ] || return 0
  log="$(find "$dir" -name mkmf.log -path '*numo*' 2>/dev/null | head -1)"
  if [ -n "$log" ]; then
    echo "--- mkmf.log (${log}) ---"
    cat "$log"
  fi
}

# A failed native build leaves an unpacked gem with no Makefile behind, which makes
# the next `bundle install` skip the gem instead of rebuilding it.
prune_numo() {
  local dir
  dir="$(gem env gemdir 2>/dev/null || true)"
  [ -n "$dir" ] || return 0
  rm -rf "$dir"/gems/numo-narray-* "$dir"/extensions/*/*/numo-narray-*
}

for recipe in "${recipes[@]}"; do
  echo "::group::bundle install (${recipe:-<no build args>})"
  set_build_args "$recipe"
  if bundle install --jobs 4 --retry 3; then
    echo "::endgroup::"
    report "numo-narray built with \`bundle config build.numo-narray '${recipe:-<none>}'\`"
    exit 0
  fi
  dump_mkmf_log
  echo "::endgroup::"
  prune_numo
done

echo "::group::bundle install (dropping the numo group)"
bundle config set --local without 'numo'
bundle install --jobs 4 --retry 3 || exit 1
echo "::endgroup::"
echo "::warning::numo-narray could not be built; specs will run without the buffer fast path"
report "numo-narray **failed to build** - this run used the pure ruby evaluator"
