(B,T,C) --> Batch dimension, time dimension (# tokens), channel dimension (value of token as integer)

Residual connections
    allow bypassing of inputs through the optimization layers as a fork, preventing exploding/vanishing gradient problem in deep-neural nets

Layer-Normalizations
    convert the mean to 0 and variance to 1 before optimizations


Self-Attention

every token at each position will emit two vectors:
1. Query - what am I looking for?
2. Key - what do I contain?
3. value - vector that gets aggregated; If you find me interesting, here is what I will communicate to you.

Affinities between tokens in a sequence is a dot-product between the Key and Query, gives a weight

weight gets dot-product with value to generate output

-attention is a communication mechanism
-no notion of space, thats why we need to encode position of tokens
-each example across batch dimension is of course processed completely independently and never 'talk' to each other

- self-attention
    key, queries, and value all coming from the same source
    nodes are self-attending

-cross-attention
    when there is a separate source of nodes that we'd like to pull information from into our nodes

scaling is used to control the variance at initialization by dividing by 1/square root of head size (dimension)