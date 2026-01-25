class BaseFunction:
    def __init__(self, data, calc_gains_fn, update_fn):
        self.n, self.d = data.shape
        self.device = data.device
        self.dtype = data.dtype
        self.data = data
        self.calculate_gains = calc_gains_fn
        self.update = update_fn
