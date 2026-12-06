module TensorStream
  # Class that defines a TensorStream variable
  class Variable < Tensor
    attr_accessor :trainable, :options, :buffer, :op
    attr_writer :value

    def initialize(data_type)
      @data_type = data_type
      @options = {}
      @is_const = false
    end

    def prepare(rank, shape, variable_scope, options = {})
      setup_initial_state(options)

      @rank = rank
      @value = nil

      scope_name = variable_scope ? variable_scope.name : nil
      variable_scope_initializer = variable_scope ? variable_scope.initializer : nil
      @name = [scope_name, options[:name] || build_name].compact.reject(&:empty?).join("/")
      @initalizer_tensor = options[:initializer] || variable_scope_initializer || TensorStream.glorot_uniform_initializer
      shape = @initalizer_tensor.shape.shape if shape.nil? && @initalizer_tensor && @initalizer_tensor.shape

      @shape = TensorShape.new(shape, rank)
      @trainable = options.fetch(:trainable, true)
    end

    def trainable?
      @trainable
    end

    def initializer
      init_op = initialized_value
      assign(init_op)
    end

    def initialized_value
      init_op = @initalizer_tensor.op
      init_op.shape = @shape || init_op.shape
      init_op.data_type = @data_type || init_op.data_type

      # in eager mode shape-dependent initializers (zeros/ones/constant
      # style ops) get evaluated at creation time, before the variable
      # shape was stamped onto them; redo the evaluation with the shape
      # in place so the cached value matches the variable
      if @graph && @graph.executing_eagerly?
        runtime = @graph.eager_runtime
        runtime.re_evaluate!(init_op) if runtime.raw_value(init_op)
      end

      init_op
    end

    def assign(value, name: nil, use_locking: false)
      TensorStream.check_data_types(self, value)
      _op(:assign, value, name: name, var_name: @name)
    end

    def read_value
      Evaluator.read_variable(@graph, @name)
    end

    ##
    # In eager mode variables expose their current stored value;
    # deferred mode keeps returning the (usually nil) static value.
    def value
      if @graph && @graph.executing_eagerly?
        raw = TensorStream::Evaluator.read_variable(@graph, @name)
        return TensorStream::Evaluator::NumoBuffer.to_value(raw) if raw
      end

      @value
    end

    def assign_add(value, name: nil)
      TensorStream.check_data_types(self, value)
      _op(:assign_add, value, data_type: data_type, name: name, var_name: @name)
    end

    def to_math(_tensor, _name_only = false, _max_depth = 99, _unused = 0)
      @name
    end

    def assign_sub(value)
      TensorStream.check_data_types(self, value)
      _op(:assign_sub, value, data_type: data_type, name: name, var_name: @name)
    end

    def self.variables_initializer(collection)
      global_variables_ops = TensorStream.get_default_graph.get_collection(collection).map do |variable|
        _op(:assign, variable.initializer, var_name: variable.name)
      end

      TensorStream.group(global_variables_ops)
    end

    def self.global_variables_initializer
      variables_initializer(TensorStream::GraphKeys::GLOBAL_VARIABLES)
    end

    def inspect
      "Variable(#{@name} shape: #{@shape || "?"} data_type: #{@data_type})"
    end

    protected

    def build_name
      "Variable#{graph.get_var_counter}:#{@rank}"
    end
  end
end
