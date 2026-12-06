#!/usr/bin/env ruby
# Micro-benchmarks for NN-layer hot paths (bias_add, reductions,
# softmax, cross entropy). Complements math_bench.rb elementwise ops.
# Usage: bundle exec ruby bench/nn_bench.rb
require "benchmark"
require "tensor_stream"

ts = TensorStream
srand(42)

def rand_matrix(rows, cols)
  Array.new(rows) { Array.new(cols) { rand } }
end

def timed(label)
  t = Benchmark.realtime { yield }
  puts format("%-34s %8.3f s", label, t)
end

ts.disable_eager_execution

ROWS = 1000
COLS = 100
A = ts.constant(rand_matrix(ROWS, COLS))
B = ts.constant(Array.new(COLS) { rand })
LABELS = ts.constant(Array.new(ROWS) { |i| Array.new(COLS, 0.0).tap { |r| r[i % COLS] = 1.0 } })

sess = ts.session

timed("nn.bias_add #{ROWS}x#{COLS}") { sess.run(ts.nn.bias_add(A, B)) }
timed("reduce_sum axis=1 #{ROWS}x#{COLS}") { sess.run(ts.reduce_sum(A, 1)) }
timed("reduce_sum axis=0 #{ROWS}x#{COLS}") { sess.run(ts.reduce_sum(A, 0)) }
timed("reduce_mean axis=1 #{ROWS}x#{COLS}") { sess.run(ts.reduce_mean(A, 1)) }
timed("softmax #{ROWS}x#{COLS}") { sess.run(ts.nn.softmax(A)) }
timed("log_softmax #{ROWS}x#{COLS}") { sess.run(ts.nn.log_softmax(A)) }
timed("cross_entropy v2 #{ROWS}x#{COLS}") { sess.run(ts.nn.softmax_cross_entropy_with_logits_v2(labels: LABELS, logits: A)) }
timed("gradients cross_entropy") { sess.run(ts.gradients(ts.nn.softmax_cross_entropy_with_logits_v2(labels: LABELS, logits: A), [A])[0]) }
