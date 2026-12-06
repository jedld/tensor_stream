module TensorStream
  ##
  # Minimal high level layer API.
  #
  # Layers create their variables on first use and reuse them when given
  # the same name, so a forward pass can be rebuilt every training step:
  #
  #   loss_fn = lambda do
  #     h = TensorStream.layers.dense(x, 16, name: "h", activation: :relu)
  #     TensorStream.layers.dense(h, 4, name: "out")
  #   end
  #
  # Combined with eager execution and tape gradients, TensorStream.fit_eager
  # trains the model:
  #
  #   optimizer = TensorStream::Train::AdamOptimizer.new(0.01)
  #   losses = TensorStream.fit_eager(optimizer, steps: 100) { loss_fn.call }
  #
  module Layers
    module_function

    ACTIVATIONS = {
      relu: ->(t) { TensorStream.nn.relu(t) },
      sigmoid: ->(t) { TensorStream.nn.sigmoid(t) },
      tanh: ->(t) { TensorStream.tanh(t) },
      softmax: ->(t) { TensorStream.nn.softmax(t) },
    }.freeze

    ##
    # Fully connected layer: output = activation(input @ kernel + bias)
    #
    # Variables are named "<name>_kernel" and "<name>_bias" and reused when
    # dense is called again with the same name (the kernel/bias initializers
    # only matter on first creation).
    def dense(input, units, name: nil, activation: nil, trainable: true,
              kernel_initializer: nil, bias_initializer: nil)
      raise "units must be an Integer" unless units.is_a?(Integer)

      graph = input.graph
      fan_in = _layer_input_shape(input).last
      name ||= "dense#{graph.next_layer_index}"

      kernel, bias = graph.layer_variables[name]
      if kernel.nil?
        kernel = TensorStream.variable(
          kernel_initializer || TensorStream.truncated_normal([fan_in, units], stddev: Math.sqrt(2.0 / fan_in)),
          name: "#{name}_kernel", trainable: trainable,
        )
        bias = TensorStream.variable(
          bias_initializer || TensorStream.zeros([units]),
          name: "#{name}_bias", trainable: trainable,
        )
        graph.layer_variables[name] = [kernel, bias]
      end

      out = TensorStream.matmul(input, kernel) + bias
      case activation
      when nil then out
      when Symbol
        fn = ACTIVATIONS[activation]
        raise "unknown activation #{activation}" if fn.nil?
        fn.call(out)
      when Proc then activation.call(out)
      else raise "activation must be a Symbol or Proc"
      end
    end

    # best effort input width: declared shape, else the evaluated value
    # (eager mode); deferred graphs with unknown shapes are rejected
    def _layer_input_shape(input)
      return input.shape.shape if input.shape.known?
      return dense_input_shape_from_value(input.value) if input.graph.executing_eagerly?

      raise "input shape for layer is unknown (use eager execution or a shape-inferable input)"
    end

    def dense_input_shape_from_value(value)
      return [] unless value.is_a?(Array)

      value.first.is_a?(Array) ? [value.size, value.first.size] : [value.size]
    end
  end
end
