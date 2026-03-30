from collections import defaultdict


INITIAL_VOCAB = {
    "l o w </w>": 5,
    "l o w e r </w>": 2,
    "n e w e s t </w>": 6,
    "w i d e s t </w>": 3,
}


def get_initial_vocab():
    """
    Retorna uma cópia do vocabulário inicial exigido no enunciado.
    """
    return INITIAL_VOCAB.copy()


def get_stats(vocab):
    """
    Conta a frequência de todos os pares adjacentes no vocabulário.

    Otimização:
    - usa variáveis locais
    - evita chamadas repetidas desnecessárias
    """
    pairs = defaultdict(int)
    pairs_add = pairs.__setitem__
    pairs_get = pairs.get

    for word, freq in vocab.items():
        symbols = word.split()
        limit = len(symbols) - 1
        for i in range(limit):
            pair = (symbols[i], symbols[i + 1])
            pairs_add(pair, pairs_get(pair, 0) + freq)

    return dict(pairs)


def merge_word_symbols(symbols, pair):
    """
    Faz a fusão de um par em uma lista de símbolos, sem regex.

    Exemplo:
    symbols = ['n', 'e', 'w', 'e', 's', 't', '</w>']
    pair = ('e', 's')
    retorno = ['n', 'e', 'w', 'es', 't', '</w>']

    Otimização:
    - evita regex
    - percorre a lista uma vez
    """
    a, b = pair
    merged = []
    i = 0
    n = len(symbols)

    while i < n:
        if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
            merged.append(a + b)
            i += 2
        else:
            merged.append(symbols[i])
            i += 1

    return merged


def merge_vocab(pair, v_in):
    """
    Faz a fusão do par mais frequente em todo o vocabulário.

    Otimização:
    - trabalha com listas de símbolos
    - evita regex e recompilações
    """
    v_out = {}

    for word, freq in v_in.items():
        symbols = word.split()
        merged_symbols = merge_word_symbols(symbols, pair)
        merged_word = " ".join(merged_symbols)
        v_out[merged_word] = freq

    return v_out


def get_most_frequent_pair(stats):
    """
    Retorna o par mais frequente.
    """
    if not stats:
        return None
    return max(stats.items(), key=lambda item: item[1])[0]


def train_bpe(vocab, num_merges=5, verbose=True):
    """
    Executa o loop principal do BPE por num_merges iterações.

    Retorna:
        final_vocab (dict)
        merges_done (list)
    """
    current_vocab = vocab.copy()
    merges_done = []

    for iteration in range(1, num_merges + 1):
        stats = get_stats(current_vocab)
        best_pair = get_most_frequent_pair(stats)

        if best_pair is None:
            if verbose:
                print(f"\nIteração {iteration}: nenhum par restante para fundir.")
            break

        best_freq = stats[best_pair]
        current_vocab = merge_vocab(best_pair, current_vocab)
        merges_done.append(best_pair)

        if verbose:
            print(f"\n=== Iteração {iteration} ===")
            print(f"Par mais frequente fundido: {best_pair} | frequência: {best_freq}")
            print("Estado atual do vocab:")
            for word, freq in current_vocab.items():
                print(f"  {word}: {freq}")

    return current_vocab, merges_done


def validate_task_1(vocab):
    """
    Validação exigida:
    o par ('e', 's') deve ter frequência 9.
    """
    stats = get_stats(vocab)
    return stats.get(("e", "s"), 0)


def contains_est_token(vocab):
    """
    Verifica se algum item do vocabulário final contém o padrão esperado.
    """
    for word in vocab:
        if "est </w>" in word or "est</w>" in word:
            return True
    return False