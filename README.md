This version code score is 0.106, the main contributions are as follows:
(1) Time features: Bucketed the time features, paying attention to make the number of buckets as uniform as possible.
(2) Warm-start scheme: Since online prediction targets clicks while offline includes clicks and impressions, impressions are treated as weak positive samples. The warm-start is applied after epoch > 3, considering only positive samples with loss_mask = 1.
(3) DNN structure: Replaced with a 2-layer SwiGLU structure.
(4) RoPE encoding.
(5) Cross-attention: Added before self-attention, using user embeddings to enhance item embeddings.
