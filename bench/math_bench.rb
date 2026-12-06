#!/usr/bin/env ruby
# Micro-benchmarks for the pure ruby evaluator hot paths.
# Usage: bundle exec ruby bench/math_bench.rb
require "benchmark"
require "tensor_stream"

ts = TensorStream
srand(42)

def rand_matrix(rows, cols)
  Array.new(rows) { Array.new(cols) { rand } }
end

def timed(label)
  t = Benchmark.realtime { yield }
  puts format("%-28s %8.3f s", label, t)
end

ts.disable_eager_execution

N = 100
A = ts.constant(rand_matrix(N, N))
B = ts.constant(rand_matrix(N, N))
S = ts.constant(2.0)
V = ts.constant(rand_matrix(1, N))
M = rand_matrix(250, 250)

sess = ts.session

timed("add  #{N}x#{N}") { sess.run(A + B) }
timed("mul  #{N}x#{N}") { sess.run(A * B) }
timed("div  #{N}x#{N}") { sess.run(A / B) }
timed("add scalar #{N}x#{N}") { sess.run(A + S) }
timed("add vector (broadcast)") { sess.run(A + V) }

big = ts.constant(rand_matrix(500, 500))
timed("exp  500x500") { sess.run(ts.exp(big)) }
timed("tanh 500x500") { sess.run(ts.tanh(big)) }
timed("sigmoid 500x500") { sess.run(ts.sigmoid(big)) }

require "matrix"
timed("matmul 250x250 (Matrix ref)") { (Matrix[*M] * Matrix[*M]).to_a }

ma = ts.constant(M)
mb = ts.constant(M)
timed("matmul 250x250 (tensor op)") { sess.run(ts.matmul(ma, mb)) }

# chained math ops: with buffer-native values no boxing happens between ops
chain = ma
50.times { |i| chain = i.even? ? ts.exp(chain + 0.1) : ts.tanh(chain) * 1.01 }
timed("chain 50 math ops 250x250") { sess.run(chain) }

# training-ish step: one dense layer forward + grads + apply gradients
ts.reset_default_graph
x = ts.placeholder(:float32, shape: [100, 50])
w = ts.variable(ts.zeros([50, 10]), name: "w")
b = ts.variable(ts.zeros([10]), name: "b")
y = ts.matmul(x, w) + b
loss = ts.reduce_mean(ts.square(y))
opt = TensorStream::Train::AdamOptimizer.new(0.001).minimize(loss)
sess2 = ts.session
sess2.run(ts.global_variables_initializer)
xs = rand_matrix(100, 50)
timed("train step (dense 100x50x10)") { 5.times { sess2.run(opt, feed_dict: { x => xs }) } }
