lib = File.expand_path("../lib", __FILE__)
$LOAD_PATH.unshift(lib) unless $LOAD_PATH.include?(lib)
require "tensor_stream/version"

Gem::Specification.new do |spec|
  spec.name          = "tensor_stream"
  spec.version       = TensorStream::VERSION
  spec.authors       = ["Joseph Emmanuel Dayo"]
  spec.email         = ["joseph.dayo@gmail.com"]

  spec.summary       = "A Pure ruby tensorflow implementation"
  spec.description   = "A reimplementation of TensorFlow for ruby. This is a ground up implementation with no dependency on TensorFlow. Effort has been made to make the programming style as near to TensorFlow as possible, comes with a pure ruby evaluator by default as well with support for an opencl evaluator."
  spec.homepage      = "https://www.github.com/jedld/tensor_stream"
  spec.license       = "MIT"

  # Prevent pushing this gem to RubyGems.org. To allow pushes either set the 'allowed_push_host'
  # to allow pushing to a single host or delete this section to allow pushing to any host.
  if spec.respond_to?(:metadata)
    spec.metadata["allowed_push_host"] = "https://rubygems.org"
    spec.metadata["source_code_uri"] = "https://github.com/jedld/tensor_stream"
    spec.metadata["changelog_uri"] = "https://github.com/jedld/tensor_stream/blob/master/CHANGELOG.md"
    spec.metadata["rubygems_mfa_required"] = "true"
  else
    raise "RubyGems 2.0 or newer is required to protect against " \
      "public gem pushes."
  end

  spec.required_ruby_version = ">= 3.1"

  spec.files = `git ls-files -z`.split("\x0").reject do |f|
    f.match(%r{^(test|spec|features)/})
  end
  spec.bindir        = "exe"
  spec.executables   = spec.files.grep(%r{^exe/}) { |f| File.basename(f) }
  spec.require_paths = ["lib"]

  spec.add_development_dependency "bundler"
  spec.add_development_dependency "rake", "~> 13.0"
  spec.add_development_dependency "rspec", "~> 3.0"
  spec.add_development_dependency "benchmark"
  spec.add_development_dependency "awesome_print"
  spec.add_development_dependency "rubocop"
  if RUBY_ENGINE == "ruby"
    spec.add_development_dependency "pry-byebug"
    # numo-narray powers the buffer fast path in the ruby evaluator. It is
    # not a hard dependency: the evaluator falls back to pure ruby when it
    # is missing. On GCC 14+ it needs: bundle config set build.numo-narray "--with-cflags=-std=gnu17"
    spec.add_development_dependency "numo-narray"
    spec.add_dependency "jpeg"
  end
  # tensor_stream-opencl is intentionally not a dependency here: the published
  # gem pins tensor_stream = 1.0.7 which conflicts with this gemspec. Install
  # it separately when running with GPU support.
  spec.add_development_dependency "colorize"
  spec.add_development_dependency "rspec_junit_formatter"
  spec.add_development_dependency "mnist-learn"
  spec.add_development_dependency "chakin-rb"
  spec.add_development_dependency "simplecov"
  spec.add_development_dependency "rubyzip"
  spec.add_dependency "deep_merge"
  spec.add_dependency "concurrent-ruby", ">= 1.3.2"
  spec.add_dependency "chunky_png"
  # gems removed from the standard library in Ruby 3.4/4.0
  spec.add_dependency "matrix"
  spec.add_dependency "ostruct"
  spec.add_dependency "base64"
end
