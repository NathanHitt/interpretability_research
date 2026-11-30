# E002 — decompilation of InterpBench SIIT models

| case | task | dir | unigram acc | stage1 edges@0.9 | stage3 edges | match acc | LoC | non-prim ops | GT heads | kept heads | head FP | head FN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | Reverse the input sequence. | bidir | 0.00 | 9 | 1 | 0.9890833333333333 | 7 | 3 | [(0, 0), (3, 0)] | [(3, 0)] | [] | [(0, 0)] |
| 7 | Returns the number of times each token occurs | bidir | 0.00 | 25 | 10 | 0.9027916666666667 | 24 | 14 | [(0, 0)] | [(0, 0), (0, 2), (0, 3)] | [(0, 2), (0, 3)] | [] |
| 8 | Identity | causal | 1.00 | 36 | 4 | 1.0 | 15 | 3 | [] | [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)] | [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)] | [] |
| 13 | Analyzes the trend (increasing, decreasing, c | bidir | 0.07 | 11 | 2 | 0.9809166666666667 | 8 | 4 | [(0, 0), (0, 1)] | [(0, 0), (0, 1)] | [] | [] |
| 13 | Analyzes the trend (increasing, decreasing, c | bidir | 0.10 | 11 | 2 | 0.9979166666666667 | 8 | 4 | [(0, 0), (0, 1)] | [(0, 0), (0, 1)] | [] | [] |
| 14 | Returns the count of 'a' in the input sequenc | bidir | 0.27 | 17 | 5 | 0.9912083333333334 | 14 | 7 | [(0, 0)] | [(0, 0), (0, 3), (1, 3)] | [(0, 3), (1, 3)] | [] |
| 19 | Removes consecutive duplicate tokens from a s | causal | 1.00 | 21 | 5 | 0.978625 | 11 | 5 | [(0, 0)] | [(0, 0), (1, 1), (1, 2)] | [(1, 1), (1, 2)] | [] |
| 19 | Removes consecutive duplicate tokens from a s | causal | 0.02 | 12 | 3 | 0.9832083333333334 | 10 | 6 | [(0, 0)] | [(0, 0), (1, 1)] | [(1, 1)] | [] |
| 24 | Identifies the first occurrence of each token | causal | 1.00 | 12 | 1 | 1.0 | 4 | 0 | [(0, 0)] | [(0, 0)] | [] | [] |
| 53 | Increment elements at odd indices by 1 | causal | 0.00 | 3 | - | 0.6826666666666666 | - | - | - | - | - | - |
| 103 | Swap consecutive numbers in a list | bidir | 0.00 | 6 | 1 | 0.9999583333333333 | 4 | 1 | [(0, 0), (2, 0)] | [(2, 0)] | [] | [(0, 0)] |

## case 2: Reverse the input sequence.  (ok)

D-RASP (with primitives):
```
1. token_x_pos = Cartesian_product(token, pos) 	  # layer 0 mlp
2. s1 = select(q=token_x_pos, k=token_x_pos, op=\circled{a})	# layer 3 head 0
3. a1 = aggregate(s=s1, v=token_x_pos) 	  # layer 3 head 0
4. a2 = aggregate(s=s1, v=token_x_pos) 	  # layer 3 head 0
5. logits1 = project(inp=a1, op=\circled{b})
6. logits2 = project(inp=a2, op=\circled{c})
7. prediction = softmax(logits1+
			logits2)
```

## case 7: Returns the number of times each token occurs in the input.  (ok)

D-RASP (with primitives):
```
1. s1 = select(q=token, k=token, op=\circled{a})	# layer 0 head 0
2. s2 = select(q=token, k=pos, op=\circled{b})	# layer 0 head 0
3. s3 = select(q=pos, k=token, op=\circled{c})	# layer 0 head 0
4. s4 = select(q=pos, k=pos, op=\circled{d})	# layer 0 head 0
5. s5 = select(k=token, op=\circled{e})
6. a1 = aggregate(s=s1+s2+s3+s4+s5, v=token) 	  # layer 0 head 0
7. a2 = aggregate(s=s1+s2+s3+s4+s5, v=pos) 	  # layer 0 head 0
8. a3 = aggregate(s=[], v=token) 	  # layer 0 head 2
9. a4 = aggregate(s=[], v=pos) 	  # layer 0 head 2
10. s6 = select(q=token, k=token, op=(k==SEP),
		special_op=(k==BOS))	# layer 0 head 3
11. s7 = select(q=pos, k=token, op=(k==SEP))	# layer 0 head 3
12. s8 = select(k=token, op=\circled{h})
13. a5 = aggregate(s=s6+s7+s8, v=token) 	  # layer 0 head 3
14. m1 = mlp(token+pos+a1+a2+a3+a4+a5) 	  # layer 0 mlp
15. m2 = mlp(a1+m1) 	  # layer 1 mlp
16. logits1 = project(inp=pos, op=\circled{i})
17. logits2 = project(inp=a1, op=\circled{j})
18. logits3 = project(inp=a2, op=\circled{k})
19. logits4 = project(inp=a3, op=\circled{l})
20. logits5 = project(inp=a4, op=\circled{m})
21. logits6 = project(inp=m1, op=(inp==out))
22. logits7 = project(inp=m2, op=(inp==out))
23. logits8 = project(op=\circled{n})
24. prediction = softmax(logits1+
			logits2+
			logits3+
			logits4+
			logits5+
			logits6+
			logits7+
			logits8)
```

## case 8: Identity  (ok)

D-RASP (with primitives):
```
1. a1 = aggregate(s=[], v=token) 	  # layer 0 head 1
2. a2 = aggregate(s=[], v=pos) 	  # layer 0 head 1
3. a3 = aggregate(s=[], v=token) 	  # layer 0 head 2
4. a4 = aggregate(s=[], v=pos) 	  # layer 0 head 2
5. a5 = aggregate(s=[], v=token) 	  # layer 0 head 3
6. a6 = aggregate(s=[], v=pos) 	  # layer 0 head 3
7. s1 = select(q=token, k=pos, op=(k is last))	# layer 1 head 2
8. a7 = aggregate(s=s1, v=a3) 	  # layer 1 head 2
9. a8 = aggregate(s=s1, v=token) 	  # layer 1 head 2
10. a9 = aggregate(s=[], v=token) 	  # layer 1 head 3
11. logits1 = project(inp=pos, op=\circled{b})
12. logits2 = project(inp=a7, op=\circled{c})
13. logits3 = project(inp=a8, op=\circled{d})
14. logits4 = project(inp=token, op=(inp==out))
15. prediction = softmax(logits1+
			logits2+
			logits3+
			logits4)
```

## case 13: Analyzes the trend (increasing, decreasing, constant) of numeric tokens.  (ok)

D-RASP (with primitives):
```
1. s1 = select(q=pos, k=pos, op=\circled{a})	# layer 0 head 0
2. a1 = aggregate(s=s1, v=token) 	  # layer 0 head 0
3. s2 = select(q=pos, k=pos, op=\circled{b})	# layer 0 head 1
4. a2 = aggregate(s=s2, v=token) 	  # layer 0 head 1
5. m1 = mlp(token+a1+a2) 	  # layer 0 mlp
6. m2 = mlp(m1) 	  # layer 1 mlp
7. logits1 = project(inp=m2, op=(inp==out))
8. prediction = softmax(logits1)
```

## case 13: Analyzes the trend (increasing, decreasing, constant) of numeric tokens.  (ok)

D-RASP (with primitives):
```
1. s1 = select(q=pos, k=pos, op=\circled{a})	# layer 0 head 0
2. a1 = aggregate(s=s1, v=token) 	  # layer 0 head 0
3. s2 = select(q=pos, k=pos, op=\circled{b})	# layer 0 head 1
4. a2 = aggregate(s=s2, v=token) 	  # layer 0 head 1
5. m1 = mlp(token+a1+a2) 	  # layer 0 mlp
6. m2 = mlp(m1) 	  # layer 1 mlp
7. logits1 = project(inp=m2, op=(inp==out))
8. prediction = softmax(logits1)
```

## case 14: Returns the count of 'a' in the input sequence.  (ok)

D-RASP (with primitives):
```
1. s1 = select(q=token, k=token, op=(uniform selection),
		special_op=(k==BOS))	# layer 0 head 0
2. s2 = select(q=pos, k=token, op=\circled{b})	# layer 0 head 0
3. a1 = aggregate(s=s1+s2, v=token) 	  # layer 0 head 0
4. a2 = aggregate(s=s1+s2, v=pos) 	  # layer 0 head 0
5. s3 = select(q=pos, k=token, op=\circled{c})	# layer 0 head 3
6. s4 = select(k=token, op=\circled{d})
7. a3 = aggregate(s=s3+s4, v=token) 	  # layer 0 head 3
8. s5 = select(q=a3, k=a3, op=(uniform selection),
		special_op=(k is last))	# layer 1 head 3
9. a4 = aggregate(s=s5, v=a1) 	  # layer 1 head 3
10. logits1 = project(inp=a4, op=\circled{f})
11. logits2 = project(inp=a1, op=\circled{g})
12. logits3 = project(inp=a4, op=\circled{h})
13. logits4 = project(op=\circled{i})
14. prediction = softmax(logits1+
			logits2+
			logits3+
			logits4)
```

## case 19: Removes consecutive duplicate tokens from a sequence.  (ok)

D-RASP (with primitives):
```
1. s1 = select(q=token, k=pos, op=\circled{a})	# layer 0 head 0
2. s2 = select(q=pos, k=token, op=\circled{b})	# layer 0 head 0
3. s3 = select(q=pos, k=pos, op=\circled{c})	# layer 0 head 0
4. a1 = aggregate(s=s1+s2+s3, v=token) 	  # layer 0 head 0
5. a2 = aggregate(s=s1+s2+s3, v=pos) 	  # layer 0 head 0
6. m1 = mlp(token+pos+a1+a2) 	  # layer 0 mlp
7. a3 = aggregate(s=[], v=m1) 	  # layer 1 head 1
8. m2 = mlp(a3+m1) 	  # layer 1 mlp
9. logits1 = project(inp=m1, op=(inp==out))
10. logits2 = project(inp=m2, op=(inp==out))
11. prediction = softmax(logits1+
			logits2)
```

## case 19: Removes consecutive duplicate tokens from a sequence.  (ok)

D-RASP (with primitives):
```
1. s1 = select(q=pos, k=pos, op=\circled{a})	# layer 0 head 0
2. s2 = select(k=pos, op=\circled{b})
3. a1 = aggregate(s=s1+s2, v=token) 	  # layer 0 head 0
4. token_x_a1 = Cartesian_product(token, a1) 	  # layer 0 mlp
5. s3 = select(q=token_x_a1, k=token_x_a1, op=\circled{c})	# layer 1 head 1
6. a2 = aggregate(s=s3, v=token_x_a1) 	  # layer 1 head 1
7. logits1 = project(inp=a2, op=\circled{d})
8. logits2 = project(inp=token_x_a1, op=\circled{e})
9. logits3 = project(inp=token_x_a1, op=\circled{f})
10. prediction = softmax(logits1+
			logits2+
			logits3)
```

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

## case 53: Increment elements at odd indices by 1  (no stage-3 run with acc>=0.9)


## case 103: Swap consecutive numbers in a list  (ok)

D-RASP (with primitives):
```
1. s1 = select(q=pos, k=pos, op=\circled{a})	# layer 2 head 0
2. a1 = aggregate(s=s1, v=token) 	  # layer 2 head 0
3. logits1 = project(inp=a1, op=(inp==out),
		special_op=(uniform selection))
4. prediction = softmax(logits1)
```
