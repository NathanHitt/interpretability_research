# smoke_dl — decompilation of InterpBench SIIT models

| case | task | dir | unigram acc | stage1 edges@0.9 | stage3 edges | match acc | LoC | non-prim ops | GT heads | kept heads | head FP | head FN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | Identifies the first occurrence of each token | causal | 1.00 | 12 | 1 | 1.0 | 4 | 0 | [(0, 0)] | [(0, 0)] | [] | [] |

## case 24: Identifies the first occurrence of each token in a sequence.  (ok)

D-RASP (with primitives):
```
1. s1 = select(q=token, k=token, op=(k==q),
		special_op=(uniform selection))	# layer 0 head 0
2. a1 = aggregate(s=s1, v=token) 	  # layer 0 head 0
3. logits1 = project(inp=a1, op=(inp==out),
		special_op=(uniform selection))
4. prediction = softmax(logits1)
```
