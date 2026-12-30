class BPETokenizer():
    def __init__(self):
        self.vocab = {}
        self.vocab_inv = {}
        for i in range(256):
            c = chr(i)
            self.vocab[c] = i
            self.vocab_inv[i] = c
        self.max_len = 1

    def encode(self, corpus : list|str):
        if type(corpus) == type('s'):
            try:
                token = self.vocab[corpus]
            except KeyError:
                token = None
            return token
        return [self.vocab[c] for c in corpus]

    def decode(self, corpus : list|int):
        if type(corpus) == type(1):
            return self.vocab_inv[corpus]
        return [self.vocab_inv[c] for c in corpus]

    def tokenize(self, corpus:str):
        if self.max_len == 1:
            return list(corpus)
        i = 0
        tokens = []
        assert(self.max_len > 0)
        while(i<len(corpus)):
            chunk = corpus[i:min(i+self.max_len, len(corpus))] + ' '
            while(len(chunk)>1):
                chunk = chunk[:-1]
                if self.encode(chunk) is not None:
                    break
            tokens.append(chunk)
            i += len(chunk)
        return tokens

    def get_most_freq_pairs(self, encoded_corpus):
        pairs = [(a,b) for a,b in zip(encoded_corpus[:-1], encoded_corpus[1:])]
        freq_d = {}
        for p in pairs:
            try:
                freq_d[p] += 1
            except KeyError:
                freq_d[p] = 1
        freq_d_sorted = dict(sorted(freq_d.items(), key=lambda item: item[1], reverse=True))
        for k,v in freq_d_sorted.items():
            return (self.decode(k[0]), self.decode(k[1])), v

    def merge_update(self, token_pair:tuple):
        new_token = token_pair[0] + token_pair[1]
        token_id = max(list(self.vocab_inv.keys())) + 1
        self.max_len = len(new_token)
        self.vocab[new_token] = token_id
        self.vocab_inv[token_id] = new_token

    def train(self, corpus:str, epochs = 50):
        for i in range(epochs):
            tokens = self.tokenize(corpus)
            token_pair, freq = self.get_most_freq_pairs(self.encode(tokens))
            self.merge_update(token_pair)
            print(token_pair, freq, self.max_len)