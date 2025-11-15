def mean_squared_error(predictions, targets):
    error = targets[0] - predictions[0]
    return error ** 2
