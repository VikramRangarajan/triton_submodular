class BaseFunction:
    def __init__(self, n, device, dtype):
        self.n = n
        self.device = device
        self.dtype = dtype

    def get_similarity_matrix(self):
        raise NotImplementedError
