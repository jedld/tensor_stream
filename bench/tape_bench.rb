#!/usr/bin/env ruby
# Tape gradients vs the symbolic gradient program.
# Usage: bundle exec ruby bench/tape_bench.rb
require "benchmark"
require "tensor_stream"

ts = TensorStream
srand(42)

def rand_matrix(rows, cols)
  Array.new(rows) { Array.new(cols) { rand } }
end

ts.disable_eager_execution

X = rand_matrix(100, 50)

def build_net
  x = TensorStream.placeholder(:float32, shape: [100, 50])
  w = TensorStream.variable(TensorStream.truncated_normal([50, 10], stddev: 1), name: "w")
  b = TensorStream.variable(TensorStream.zeros([10]), name: "b")
  y = TensorStream.matmul(x, w) + b
  loss = TensorStream.reduce_mean(TensorStream.square(y - 0.5))
  [x, w, b, loss]
end

# symbolic: gradient program evaluated as part of the session run
x, w, b, loss = build_net
gs = ts.gradients(loss, [w, b])
sess = ts.session
sess.run(ts.global_variables_initializer)
t_sym = Benchmark.realtime do
  5.times { sess.run([loss, gs], feed_dict: {x => X}) }
end

# tape: forward recording + op-local backward kernels
ts.reset_default_graph
x, w, b, loss = build_net
sess = ts.session
sess.run(ts.global_variables_initializer)
t_tape = Benchmark.realtime do
  5.times { ts.tape_gradients(loss, [w, b], feed_dict: {x => X}, session: sess) }
end

puts format("dense 100x50->10 loss+grads x5   symbolic %8.3f s | tape %8.3f s", t_sym, t_tape)

# bigger layer
ts.reset_default_graph
X2 = rand_matrix(200, 200)
x = ts.placeholder(:float32, shape: [200, 200])
w = ts.variable(ts.truncated_normal([200, 200], stddev: 1), name: "w2")
b = ts.variable(ts.zeros([200]), name: "b2")
y = ts.matmul(x, w) + b
loss = ts.reduce_mean(ts.square(y - 0.5))
gs = ts.gradients(loss, [w, b])
sess = ts.session
sess.run(ts.global_variables_initializer)
t_sym = Benchmark.realtime { 3.times { sess.run([loss, gs], feed_dict: {x => X2}) } }

ts.reset_default_graph
x = ts.placeholder(:float32, shape: [200, 200])
w = ts.variable(ts.truncated_normal([200, 200], stddev: 1), name: "w2")
b = ts.variable(ts.zeros([200]), name: "b2")
y = ts.matmul(x, w) + b
loss = ts.reduce_mean(ts.square(y - 0.5))
sess = ts.session
sess.run(ts.global_variables_initializer)
t_tape = Benchmark.realtime { 3.times { ts.tape_gradients(loss, [w, b], feed_dict: {x => X2}, session: sess) } }

puts format("dense 200x200->200 loss+grads x3 symbolic %8.3f s | tape %8.3f s", t_sym, t_tape)
