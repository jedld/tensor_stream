module TensorStream
  module Train
    # convenience methods used for training
    module Utils
      def gradient_descent_optimizer(learning_rate)
        TensorStream::Train::GradientDescentOptimizer.new(learning_rate)
      end

      def momentum_optimizer(learning_rate, momentum = 0.0, use_nesterov: false)
        TensorStream::Train::MomentumOptimizer.new(learning_rate, momentum, use_nesterov: use_nesterov)
      end

      def adam_optimizer(learning_rate, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8)
        TensorStream::Train::AdamOptimizer.new(learning_rate, beta1, beta2, epsilon)
      end

      def adagrad_optimizer(learning_rate, initial_accumulator_value = 0.1)
        TensorStream::Train::AdagradOptimizer.new(learning_rate, initial_accumulator_value)
      end

      def adadelta_optimizer(learning_rate, rho = 0.95, epsilon = 1e-8)
        TensorStream::Train::AdadeltaOptimizer.new(learning_rate, rho, epsilon)
      end

      def rmsprop_optimizer(learning_rate, decay = 0.9, momentum = 0.0, epsilon = 1e-10, centered: false)
        TensorStream::Train::RMSPropOptimizer.new(learning_rate, decay, momentum, epsilon, centered: centered)
      end

      def create_global_step(graph = nil)
        target_graph = graph || TensorStream.get_default_graph
        raise TensorStream::ValueError, '"global_step" already exists.' unless get_global_step(target_graph).nil?

        TensorStream.variable_scope.get_variable(TensorStream::GraphKeys::GLOBAL_STEP, shape: [],
                                                                                       dtype: :int64,
                                                                                       initializer: TensorStream.zeros_initializer,
                                                                                       trainable: false,
                                                                                       collections: [TensorStream::GraphKeys::GLOBAL_VARIABLES,
                                                                                                     TensorStream::GraphKeys::GLOBAL_STEP,])
      end

      def get_global_step(graph = nil)
        target_graph = graph || TensorStream.get_default_graph
        global_step_tensors = target_graph.get_collection(TensorStream::GraphKeys::GLOBAL_STEP)
        global_step_tensor = if global_step_tensors.nil? || global_step_tensors.empty?
          begin
            target_graph.get_tensor_by_name("global_step:0")
          rescue TensorStream::KeyError
            nil
          end
        elsif global_step_tensors.size == 1
          global_step_tensors[0]
        else
          TensorStream.logger.error("Multiple tensors in global_step collection.")
          nil
        end
        global_step_tensor
      end
    end
  end
end
