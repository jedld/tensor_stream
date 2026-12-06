module TensorStream
  class EvaluatorUtils
    extend TensorStream::StringHelper

    ##
    # Resolves evaluator names (:ruby, :opencl, "ruby", class objects) to
    # evaluator classes. nil/empty means all registered evaluators.
    #
    # NOTE: must not memoize on the class: different Sessions can request
    # different evaluator sets (e.g. eager pins :ruby).
    def self.get_evaluator_classes(evaluators)
      return TensorStream::Evaluator.default_evaluators if evaluators.nil?
      return TensorStream::Evaluator.default_evaluators if evaluators.is_a?(Array) && evaluators.empty?

      names = evaluators.is_a?(Array) ? evaluators : [evaluators]
      names.collect { |name| evaluator_class(name) }
    end

    def self.evaluator_class(name)
      return name if name.is_a?(Class)

      camel = camelize(name.to_s)
      begin
        Object.const_get("TensorStream::Evaluator::#{camel}")
      rescue NameError
        Object.const_get("TensorStream::Evaluator::#{camel}Evaluator")
      end
    end
  end
end
