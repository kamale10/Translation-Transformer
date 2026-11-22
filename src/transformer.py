import numpy as np
import h5py
import json

rng = np.random.default_rng(seed=42)

def forward(w, b, x):
  return x @ w.T + b

def relu_forward(x):
  return np.maximum(0,x)

def back(w, x, dz):
  dw = dz.T @ x
  db = np.sum(dz, axis=0)
  dx = dz @ w
  return dw, db, dx

def relu_back(dz, z):
  dz[z <= 0] = 0
  return dz

def ffn_forward(w1, b1, w2, b2, x):
    # 1st linear
    z1 = forward(w1, b1, x)   # (batch, hidden_dim)
    # ReLU
    a1 = relu_forward(z1)     # (batch, hidden_dim)
    # 2nd linear
    z2 = forward(w2, b2, a1)  # (batch, embed_dim)
    cache = (a1, z1, w2, w1, x)
    return z2, cache

def ffn_backward(dz2, cache):
    # Backprop through 2nd linear
    a1, z1, w2, w1, x = cache
    dw2, db2, da1 = back(w2, a1, dz2)

    # Backprop through ReLU
    dz1 = relu_back(da1, z1)

    # Backprop through 1st linear
    dw1, db1, dx = back(w1, x, dz1)

    return dw1, db1, dw2, db2, dx

def positional_encoding(seq_len, d_model):
    PE = np.zeros((seq_len, d_model))
    positions = np.arange(seq_len)[:, np.newaxis]  # (seq_len, 1)
    dims = np.arange(d_model)[np.newaxis, :]       # (1, d_model)

    # compute div term (denominator scaling)
    div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))

    PE[:, 0::2] = np.sin(positions * div_term)   # even dims
    PE[:, 1::2] = np.cos(positions * div_term)

    return PE  # shape: (seq_len, d_model)

def softmax(x):
    # numerically stable softmax
    x_shifted = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def softmax_back(dL_A, A):
    """
    Backprop through row-wise softmax.
    dL_A: upstream gradient, shape (n, n)
    A: forward softmax output, shape (n, n)
    returns dL_x, same shape as A
    """
    n = A.shape[0]
    dL_x = np.zeros_like(A)

    for i in range(n):   # loop over rows
        a = A[i].reshape(-1, 1)             # (n, 1)
        J = np.diagflat(a) - a @ a.T        # (n, n)
        dL_x[i] = J @ dL_A[i]               # (n,)
    return dL_x

def single_head_forward(embed_len, seq_len, d_k, X, wq, wk, wv):

  Q = X @ wq      #seq_len, d_k
  K = X @ wk      #seq_len, d_k
  V = X @ wv      #seq_len, d_k

  scores = (Q @ K.T) / np.sqrt(d_k)
  A = softmax(scores)         #seq_len, seq_len
  O_h = A @ V     #seq_len, d_k
  return O_h, A, Q, K, V, wq, wk, wv

def cross_single_head_forward(embed_len, seq_len, d_k, X1, X2, wq, wk, wv):

  Q = X2 @ wq      #seq_len, d_k
  K = X1 @ wk      #seq_len, d_k
  V = X1 @ wv      #seq_len, d_k

  scores = (Q @ K.T) / np.sqrt(d_k)
  A = softmax(scores)         #seq_len, seq_len
  O_h = A @ V     #seq_len, d_k
  return O_h, A, Q, K, V, wq, wk, wv

def masked_single_head_forward(embed_len, seq_len, d_k, X, wq, wk, wv):

  Q = X @ wq      #seq_len, d_k
  K = X @ wk      #seq_len, d_k
  V = X @ wv      #seq_len, d_k

  mask = np.triu(np.ones((seq_len, seq_len)), k=1)
  scores = (Q @ K.T) / np.sqrt(d_k)
  scores = scores + mask * -1e9

  A = softmax(scores)         #seq_len, seq_len
  O_h = A @ V     #seq_len, d_k
  return O_h, A, Q, K, V, wq, wk, wv

def single_head_back(d_k, X, O_h, A, Q, K, V, wq, wk, wv, dL_Oh):
    dL_V = A.T @ dL_Oh          # (seq_len, d_k)
    dL_A = dL_Oh @ V.T          # (seq_len, seq_len)

    dL_S = softmax_back(dL_A, A) / np.sqrt(d_k)  # (seq_len, seq_len)

    dL_Q = dL_S @ K             # (seq_len, d_k)
    dL_K = dL_S.T @ Q           # (seq_len, d_k)

    dL_wq = X.T @ dL_Q          # (embed_len, d_k)
    dL_wk = X.T @ dL_K
    dL_wv = X.T @ dL_V

    dL_X = dL_Q @ wq.T + dL_K @ wk.T + dL_V @ wv.T

    return dL_X, dL_wq, dL_wk, dL_wv

def cross_single_head_back(d_k, X1, X2, O_h, A, Q, K, V, wq, wk, wv, dL_Oh):
    dL_V = A.T @ dL_Oh          # (seq_len, d_k)
    dL_A = dL_Oh @ V.T          # (seq_len, seq_len)

    dL_S = softmax_back(dL_A, A) / np.sqrt(d_k)  # (seq_len, seq_len)

    dL_Q = dL_S @ K             # (seq_len, d_k)
    dL_K = dL_S.T @ Q           # (seq_len, d_k)

    dL_wq = X2.T @ dL_Q          # (embed_len, d_k)
    dL_wk = X1.T @ dL_K
    dL_wv = X1.T @ dL_V

    dL_X1 = dL_K @ wk.T + dL_V @ wv.T
    dL_X2 = dL_Q @ wq.T

    return dL_X1, dL_X2, dL_wq, dL_wk, dL_wv

def multi_head_forward(embed_len, seq_len, num_heads, X, wq_list, wk_list, wv_list):
  d_k = embed_len // num_heads
  heads = []
  for i in range(num_heads):
    heads.append(single_head_forward(embed_len, seq_len, d_k, X, wq_list[i], wk_list[i], wv_list[i]))

  heads_out = []
  for head in heads:
    O_h, A, Q, K, V, wq, wk, wv = head
    heads_out.append(O_h)

  O = np.concatenate(heads_out, axis=1)   #seq_len, embed_len
  return O, heads

def masked_multi_head_forward(embed_len, seq_len, num_heads, X, wq_list, wk_list, wv_list):
  d_k = embed_len // num_heads
  heads = []
  for i in range(num_heads):
    heads.append(masked_single_head_forward(embed_len, seq_len, d_k, X, wq_list[i], wk_list[i], wv_list[i]))

  heads_out = []
  for head in heads:
    O_h, A, Q, K, V, wq, wk, wv = head
    heads_out.append(O_h)

  O = np.concatenate(heads_out, axis=1)   #seq_len, embed_len
  return O, heads

def cross_multi_head_forward(embed_len, seq_len, num_heads, X1, X2, wq_list, wk_list, wv_list):
  d_k = embed_len // num_heads
  heads = []
  for i in range(num_heads):
    heads.append(cross_single_head_forward(embed_len, seq_len, d_k, X1, X2, wq_list[i], wk_list[i], wv_list[i]))

  heads_out = []
  for head in heads:
    O_h, A, Q, K, V, wq, wk, wv = head
    heads_out.append(O_h)

  O = np.concatenate(heads_out, axis=1)   #seq_len, embed_len
  return O, heads

def multi_head_back(embed_len, seq_len, num_heads, X, O, heads, dL_O):
    d_k = embed_len // num_heads
    dL_Ohs = np.split(dL_O, num_heads, axis=1)

    dL_X_total = np.zeros_like(X)
    dL_wq_list, dL_wk_list, dL_wv_list = [], [], []

    for i in range(num_heads):
        O_h, A, Q, K, V, wq, wk, wv = heads[i]
        dL_X, dL_wq, dL_wk, dL_wv = single_head_back(
            d_k, X, O_h, A, Q, K, V, wq, wk, wv, dL_Ohs[i]
        )
        dL_X_total += dL_X
        dL_wq_list.append(dL_wq)
        dL_wk_list.append(dL_wk)
        dL_wv_list.append(dL_wv)

    return dL_X_total, dL_wq_list, dL_wk_list, dL_wv_list

def cross_multi_head_back(embed_len, seq_len, num_heads, X1, X2, O, heads, dL_O):
    d_k = embed_len // num_heads
    dL_Ohs = np.split(dL_O, num_heads, axis=1)

    dL_X1_total = np.zeros_like(X1)
    dL_X2_total = np.zeros_like(X2)
    dL_wq_list, dL_wk_list, dL_wv_list = [], [], []

    for i in range(num_heads):
        O_h, A, Q, K, V, wq, wk, wv = heads[i]
        dL_X1, dL_X2, dL_wq, dL_wk, dL_wv = cross_single_head_back(
            d_k, X1, X2, O_h, A, Q, K, V, wq, wk, wv, dL_Ohs[i]
        )
        dL_X1_total += dL_X1
        dL_X2_total += dL_X2
        dL_wq_list.append(dL_wq)
        dL_wk_list.append(dL_wk)
        dL_wv_list.append(dL_wv)

    return dL_X1_total, dL_X2_total, dL_wq_list, dL_wk_list, dL_wv_list

def layernorm_forward(x, gamma, beta, eps=1e-5):
    """
    x: (seq_len, embed_dim)
    gamma: (embed_dim,)
    beta: (embed_dim,)
    """
    mu = np.mean(x, axis=-1, keepdims=True)   # (seq_len, 1)
    var = np.var(x, axis=-1, keepdims=True)   # (seq_len, 1)

    xhat = (x - mu) / np.sqrt(var + eps)      # (seq_len, embed_dim)
    out = gamma * xhat + beta                 # broadcasts (embed_dim,)

    cache = (xhat, mu, var, gamma, eps)
    return out, cache


def layernorm_backward(dout, cache):
    """
    dout: (seq_len, embed_dim)
    """
    xhat, mu, var, gamma, eps = cache
    N = xhat.shape[1]  # embed_dim

    # Grad wrt gamma, beta
    dgamma = np.sum(dout * xhat, axis=0)   # (embed_dim,)
    dbeta = np.sum(dout, axis=0)           # (embed_dim,)

    dxhat = dout * gamma                   # (seq_len, embed_dim)

    # Per token normalization
    dvar = np.sum(dxhat * (xhat * -0.5) / (var + eps), axis=-1, keepdims=True)
    dmu = np.sum(-dxhat / np.sqrt(var + eps), axis=-1, keepdims=True) + \
          dvar * np.mean(-2 * xhat * np.sqrt(var + eps), axis=-1, keepdims=True)

    dx = dxhat / np.sqrt(var + eps) + dvar * 2 * (xhat * np.sqrt(var + eps)) / N + dmu / N

    return dx, dgamma, dbeta

def embed_backward(dX, indices, vocab_size):
    """
    dX: (seq_len, embed_dim) gradient wrt embedded sequence
    indices: (seq_len,) int array of vocab indices
    vocab_size: number of tokens in vocab
    """
    grad_embed = np.zeros((vocab_size, dX.shape[1]), dtype=np.float32)
    np.add.at(grad_embed, indices, dX)  # scatter-add into vocab rows
    return grad_embed

def cross_entropy_loss(output, ground):
  return -np.mean(np.sum(ground * np.log(output + 1e-9), axis=1))

def embedding(array, embeddings):
   return embeddings[array]

def transformer_forward(X_pre, Y_pre, embed_len, seq_len, num_heads, weights):
  X = embedding(X_pre, weights["en_embed"]) + positional_encoding(seq_len, embed_len)
  Y = embedding(Y_pre, weights["ar_embed"]) + positional_encoding(seq_len, embed_len)

  d_k = embed_len // num_heads
  O_enc, heads_enc = multi_head_forward(embed_len, seq_len, num_heads, X, weights['wq_list_enc'], weights['wk_list_enc'], weights['wv_list_enc'])

  res1 = O_enc + X
  res1_norm, cache1 = layernorm_forward(res1, weights['gamma1'], weights['beta1'])

  z2_ffn1, cache_ffn1 = ffn_forward(weights['w1_ffn1'], weights['b1_ffn1'], weights['w2_ffn1'], weights['b2_ffn1'], res1_norm)

  res2 = z2_ffn1 + res1_norm
  res2_norm, cache2 = layernorm_forward(res2, weights['gamma2'], weights['beta2'])

  O_dec, heads_dec = masked_multi_head_forward(embed_len, seq_len, num_heads, Y, weights['wq_list_dec'], weights['wk_list_dec'], weights['wv_list_dec'])

  res3 = O_dec + Y
  res3_norm, cache3 = layernorm_forward(res3, weights['gamma3'], weights['beta3'])

  O_cross, heads_cross = cross_multi_head_forward(embed_len, seq_len, num_heads, res2_norm, res3_norm, weights['wq_list_cross'], weights['wk_list_cross'], weights['wv_list_cross'])

  res4 = O_cross + res3_norm
  res4_norm, cache4 = layernorm_forward(res4, weights['gamma4'], weights['beta4'])

  z2_ffn2, cache_ffn2 = ffn_forward(weights['w1_ffn2'], weights['b1_ffn2'], weights['w2_ffn2'], weights['b2_ffn2'], res4_norm)

  res5 = z2_ffn2 + res4_norm
  res5_norm, cache5 = layernorm_forward(res5, weights['gamma5'], weights['beta5'])

  output = res5_norm @ weights['w_lin'] + weights['b_lin']
  output_soft = softmax(output)
  
  outputs = {
        # Final linear/softmax
        "output": output,                # logits before softmax
        "output_soft": output_soft,      # softmax probs
        "res5_norm": res5_norm,          # input to final linear
        "w_lin": weights['w_lin'],

        # Decoder block 2 (FFN + LN5 + LN4 + cross-attention)
        "cache5": cache5,
        "cache_ffn2": cache_ffn2,
        "cache4": cache4,
        "O_cross": O_cross,
        "heads_cross": heads_cross,
        "res2_norm": res2_norm,          # encoder context for cross-attn (X1)
        "res3_norm": res3_norm,          # decoder context for cross-attn (X2)

        # Decoder block 1 (masked self-attn + LN3)
        "cache3": cache3,
        "O_dec": O_dec,
        "heads_dec": heads_dec,

        # Encoder block (FFN + LN2 + LN1 + self-attn)
        "cache2": cache2,
        "cache_ffn1": cache_ffn1,
        "cache1": cache1,
        "O_enc": O_enc,
        "heads_enc": heads_enc,
  }
  return outputs

def transformer_backward(embed_len, seq_len, num_heads, outputs, X_pre, Y_pre, ground, x_vocab_size, y_vocab_size, weights):
  X = embedding(X_pre, weights["en_embed"]) + positional_encoding(seq_len, embed_len)
  Y = embedding(Y_pre, weights["ar_embed"]) + positional_encoding(seq_len, embed_len)

  d_k = embed_len // num_heads
  loss = cross_entropy_loss(outputs['output_soft'], ground)
  dL_O = outputs['output_soft'] - ground
  dw_lin = outputs['res5_norm'].T @ dL_O
  db_lin = np.sum(dL_O, axis=0)
  dres5_norm = dL_O @ outputs['w_lin'].T

  dres5, dgamma5, dbeta5 = layernorm_backward(dres5_norm, outputs['cache5'])
  dw1_ffn2, db1_ffn2, dw2_ffn2, db2_ffn2, dx_ffn2 = ffn_backward(dres5, outputs['cache_ffn2'])
  dres4_norm = dx_ffn2 + dres5

  dres4, dgamma4, dbeta4 = layernorm_backward(dres4_norm, outputs['cache4'])

  dX1_total_cross, dX2_total_cross, dwq_list_cross, dwk_list_cross, dwv_list_cross = cross_multi_head_back(embed_len, seq_len, num_heads, outputs['res2_norm'], outputs['res3_norm'], outputs['O_cross'], outputs['heads_cross'], dres4)

  #Pass to Y
  dres3_norm = dres4 + dX2_total_cross
  dres3, dgamma3, dbeta3 = layernorm_backward(dres3_norm, outputs['cache3'])
  dY_total_dec, dwq_list_dec, dwk_list_dec, dwv_list_dec = multi_head_back(embed_len, seq_len, num_heads, Y, outputs['O_dec'], outputs['heads_dec'], dres3)
  dY = dY_total_dec + dres3
  dY = embed_backward(dY, Y_pre, y_vocab_size)

  #Pass to X
  dres2, dgamma2, dbeta2 = layernorm_backward(dX1_total_cross, outputs['cache2'])
  dw1_ffn1, db1_ffn1, dw2_ffn1, db2_ffn1, dx_ffn1 = ffn_backward(dres2, outputs['cache_ffn1'])
  dres1_norm = dx_ffn1 + dres2
  dres1, dgamma1, dbeta1 = layernorm_backward(dres1_norm, outputs['cache1'])
  dX_total_enc, dwq_list_enc, dwk_list_enc, dwv_list_enc = multi_head_back(embed_len, seq_len, num_heads, X, outputs['O_enc'], outputs['heads_enc'], dres1)
  dX = dX_total_enc + dres1
  dX = embed_backward(dX, X_pre, x_vocab_size)

  derivatives = {}
  derivatives['w_lin'] = dw_lin
  derivatives['b_lin'] = db_lin
  derivatives['wq_list_enc'] = dwq_list_enc
  derivatives['wk_list_enc'] = dwk_list_enc
  derivatives['wv_list_enc'] = dwv_list_enc
  derivatives['wq_list_dec'] = dwq_list_dec
  derivatives['wk_list_dec'] = dwk_list_dec
  derivatives['wv_list_dec'] = dwv_list_dec
  derivatives['wq_list_cross'] = dwq_list_cross
  derivatives['wk_list_cross'] = dwk_list_cross
  derivatives['wv_list_cross'] = dwv_list_cross
  derivatives['w1_ffn1'] = dw1_ffn1
  derivatives['b1_ffn1'] = db1_ffn1
  derivatives['w2_ffn1'] = dw2_ffn1
  derivatives['b2_ffn1'] = db2_ffn1
  derivatives['w1_ffn2'] = dw1_ffn2
  derivatives['b1_ffn2'] = db1_ffn2
  derivatives['w2_ffn2'] = dw2_ffn2
  derivatives['b2_ffn2'] = db2_ffn2
  derivatives['gamma1'] = dgamma1
  derivatives['beta1'] = dbeta1
  derivatives['gamma2'] = dgamma2
  derivatives['beta2'] = dbeta2
  derivatives['gamma3'] = dgamma3
  derivatives['beta3'] = dbeta3
  derivatives['gamma4'] = dgamma4
  derivatives['beta4'] = dbeta4
  derivatives['gamma5'] = dgamma5
  derivatives['beta5'] = dbeta5
  derivatives['en_embed'] = dX
  derivatives['ar_embed'] = dY

  return derivatives


def weight_init(embed_len, num_heads, x_vocab_size, y_vocab_size):
    d_k = embed_len // num_heads
    
    weights = {}

    ar_embed = np.random.uniform(-0.05, 0.05, (y_vocab_size, 128)).astype(np.float32)
    en_embed = np.random.uniform(-0.05, 0.05, (x_vocab_size, 128)).astype(np.float32)

    wq_list_enc = []
    wk_list_enc = []
    wv_list_enc = []
    wq_list_dec = []
    wk_list_dec = []
    wv_list_dec = []
    wq_list_cross = []
    wk_list_cross = []
    wv_list_cross = []
    for i in range(num_heads):
        wq_list_enc.append(rng.normal(0, np.sqrt(1 / embed_len), size=(embed_len, d_k)))
        wk_list_enc.append(rng.normal(0, np.sqrt(1 / embed_len), size=(embed_len, d_k)))
        wv_list_enc.append(rng.normal(0, np.sqrt(1 / embed_len), size=(embed_len, d_k)))
        wq_list_dec.append(rng.normal(0, np.sqrt(1 / embed_len), size=(embed_len, d_k)))
        wk_list_dec.append(rng.normal(0, np.sqrt(1 / embed_len), size=(embed_len, d_k)))
        wv_list_dec.append(rng.normal(0, np.sqrt(1 / embed_len), size=(embed_len, d_k)))
        wq_list_cross.append(rng.normal(0, np.sqrt(1 / embed_len), size=(embed_len, d_k)))
        wk_list_cross.append(rng.normal(0, np.sqrt(1 / embed_len), size=(embed_len, d_k)))
        wv_list_cross.append(rng.normal(0, np.sqrt(1 / embed_len), size=(embed_len, d_k)))

    w1_ffn1 = rng.normal(0, np.sqrt(1 / embed_len), size=(embed_len * 4, embed_len))
    b1_ffn1 = np.zeros(embed_len * 4)
    w2_ffn1 = rng.normal(0, np.sqrt(1 / embed_len), size=(embed_len, embed_len * 4))
    b2_ffn1 = np.zeros(embed_len)
    w1_ffn2 = rng.normal(0, np.sqrt(1 / embed_len), size=(embed_len * 4, embed_len))
    b1_ffn2 = np.zeros(embed_len * 4)
    w2_ffn2 = rng.normal(0, np.sqrt(1 / embed_len), size=(embed_len, embed_len * 4))
    b2_ffn2 = np.zeros(embed_len)

    gamma1 = np.ones(embed_len)
    beta1 = np.zeros(embed_len)
    gamma2 = np.ones(embed_len)
    beta2 = np.zeros(embed_len)
    gamma3 = np.ones(embed_len)
    beta3 = np.zeros(embed_len)
    gamma4 = np.ones(embed_len)
    beta4 = np.zeros(embed_len)
    gamma5 = np.ones(embed_len)
    beta5 = np.zeros(embed_len)

    w_lin = rng.normal(0, np.sqrt(1 / embed_len), size=(embed_len, y_vocab_size))
    b_lin = np.zeros(y_vocab_size)

    weights['ar_embed'] = ar_embed
    weights['en_embed'] = en_embed
    weights['wq_list_enc'] = wq_list_enc
    weights['wk_list_enc'] = wk_list_enc
    weights['wv_list_enc'] = wv_list_enc
    weights['wq_list_dec'] = wq_list_dec
    weights['wk_list_dec'] = wk_list_dec
    weights['wv_list_dec'] = wv_list_dec
    weights['wq_list_cross'] = wq_list_cross
    weights['wk_list_cross'] = wk_list_cross
    weights['wv_list_cross'] = wv_list_cross
    weights['w1_ffn1'] = w1_ffn1
    weights['b1_ffn1'] = b1_ffn1
    weights['w2_ffn1'] = w2_ffn1
    weights['b2_ffn1'] = b2_ffn1
    weights['w1_ffn2'] = w1_ffn2
    weights['b1_ffn2'] = b1_ffn2
    weights['w2_ffn2'] = w2_ffn2
    weights['b2_ffn2'] = b2_ffn2
    weights['gamma1'] = gamma1
    weights['beta1'] = beta1
    weights['gamma2'] = gamma2
    weights['beta2'] = beta2
    weights['gamma3'] = gamma3
    weights['beta3'] = beta3
    weights['gamma4'] = gamma4
    weights['beta4'] = beta4
    weights['gamma5'] = gamma5
    weights['beta5'] = beta5
    weights['w_lin'] = w_lin
    weights['b_lin'] = b_lin

    return weights


def adam_init(weights):
    adam_state = {
        "m": {},
        "v": {}
    }

    for key, val in weights.items():
        if isinstance(val, list):
            # For multi-head lists
            adam_state["m"][key] = [np.zeros_like(w) for w in val]
            adam_state["v"][key] = [np.zeros_like(w) for w in val]
        else:
            adam_state["m"][key] = np.zeros_like(val)
            adam_state["v"][key] = np.zeros_like(val)
    
    return adam_state 


def adam_update(weights, adam_state, gradients, t, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
    for key in weights:
        if isinstance(weights[key], list):
            for i in range(len(weights[key])):
                # Update moments
                adam_state["m"][key][i] = beta1 * adam_state["m"][key][i] + (1 - beta1) * gradients[key][i]
                adam_state["v"][key][i] = beta2 * adam_state["v"][key][i] + (1 - beta2) * np.square(gradients[key][i])

                # Bias correction
                m_hat = adam_state["m"][key][i] / (1 - beta1**t)
                v_hat = adam_state["v"][key][i] / (1 - beta2**t)

                # Parameter update
                weights[key][i] -= learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
        else:
            adam_state["m"][key] = beta1 * adam_state["m"][key] + (1 - beta1) * gradients[key]
            adam_state["v"][key] = beta2 * adam_state["v"][key] + (1 - beta2) * np.square(gradients[key])

            m_hat = adam_state["m"][key] / (1 - beta1**t)
            v_hat = adam_state["v"][key] / (1 - beta2**t)

            weights[key] -= learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)

def make_ground(indices, vocab_size):
  seq_len = len(indices)
  ground = np.zeros((seq_len, vocab_size), dtype=np.float32)

  # Shifted: ground[t] = indices[t-1]
  for t in range(1, seq_len):
      ground[t, indices[t - 1]] = 1.0
  
  return ground

def training(X, Y, embed_len, seq_len, num_heads, x_vocab_size, y_vocab_size, t, epochs):
  for i in range(epochs):
    loss = 0
    for a in range(len(X)):
      weights = weight_init(embed_len, num_heads, x_vocab_size, y_vocab_size)
      adam_state = adam_init(weights)
      outputs = transformer_forward(X[a], Y[a], embed_len, seq_len, num_heads, weights)
      gradients = transformer_backward(embed_len, seq_len, num_heads, outputs, X[a], Y[a], make_ground(Y[a], y_vocab_size), x_vocab_size, y_vocab_size, weights)
      adam_update(weights, adam_state, gradients, t, 0.00001)
      loss += cross_entropy_loss(outputs['output_soft'], make_ground(Y[a], y_vocab_size))
      t += 1
    print(i, loss)


def main():

  embed_len = 128
  seq_len = 120
  num_heads = 8
  t = 1
  epochs = 10

  with open("meta.json", "r", encoding="utf-8") as f:
    meta = json.load(f)
    en_lst = meta["en_lst"]
    ar_lst = meta["ar_lst"]
  x_vocab_size = len(en_lst)
  y_vocab_size = len(ar_lst)

  with h5py.File("data.h5", "r") as f:
    ar_tokenized = f["ar_tokenized"][:] 
    en_tokenized = f["en_tokenized"][:]
  print(ar_tokenized)
  
  training(en_tokenized, ar_tokenized, embed_len, seq_len, num_heads, x_vocab_size, y_vocab_size, t, epochs)
      


if __name__ == "__main__":
    main()