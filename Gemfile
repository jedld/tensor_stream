source "https://rubygems.org"

# Specify your gem's dependencies in tensor_stream.gemspec
gemspec

# Optional evaluator fast path (see README). numo-narray 0.9.2.1 is the last
# release and fails to build on GCC 14+/some ruby mkmf configs; the evaluator
# degrades to pure ruby when it is absent, so it lives in its own group and
# CI falls back to `BUNDLE_WITHOUT=numo` when it cannot compile.
group :numo, optional: true do
  gem "numo-narray", platforms: :ruby
end
