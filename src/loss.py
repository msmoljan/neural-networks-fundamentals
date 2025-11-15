def mean_squared_error(predictions, targets):
    squared_errors = [(target - prediction) ** 2 for prediction, target in zip(predictions, targets)]
    return sum(squared_errors) / len(squared_errors)
