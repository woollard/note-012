# Note 12b prefix examples

Family `n12b-v1-0000`, k = 8 (the k = 4 items are analogous). Generated from `n12b/n12b_stimuli.json` (sha256 `d57cd99ae7ca`). Each prompt ends with the native boundary `<|end_message|><|message_model|><|content_text|>ANSWER: Box`; the scored quantity is the next-token distribution over the 40 candidate names. Oracle fields are never rendered.

## FULL, r = 0 (j = 8)

Correct full reasoning prefix (j of k steps written). r = 0 is the copy control; r = 2 is the primary cell.

```text
Need start at Virun and move 8 times.
Move 1: Virun -> Rasur.
Move 2: Rasur -> Natan.
Move 3: Natan -> Neser.
Move 4: Neser -> Rebon.
Move 5: Rebon -> Zetov.
Move 6: Zetov -> Levuv.
Move 7: Levuv -> Vefes.
Move 8: Vefes -> Boloz.
```

- Supplied state: `Boloz`; prompt-correct target s_k: `Boloz`
- Prompt tokens: 692

## FULL, r = 1 (j = 7)

Correct full reasoning prefix (j of k steps written). r = 0 is the copy control; r = 2 is the primary cell.

```text
Need start at Virun and move 8 times.
Move 1: Virun -> Rasur.
Move 2: Rasur -> Natan.
Move 3: Natan -> Neser.
Move 4: Neser -> Rebon.
Move 5: Rebon -> Zetov.
Move 6: Zetov -> Levuv.
Move 7: Levuv -> Vefes.
```

- Supplied state: `Vefes`; prompt-correct target s_k: `Boloz`
- Prompt tokens: 681

## FULL, r = 2 (j = 6)

Correct full reasoning prefix (j of k steps written). r = 0 is the copy control; r = 2 is the primary cell.

```text
Need start at Virun and move 8 times.
Move 1: Virun -> Rasur.
Move 2: Rasur -> Natan.
Move 3: Natan -> Neser.
Move 4: Neser -> Rebon.
Move 5: Rebon -> Zetov.
Move 6: Zetov -> Levuv.
```

- Supplied state: `Levuv`; prompt-correct target s_k: `Boloz`
- Prompt tokens: 670

## FULL, r = 3 (j = 5)

Correct full reasoning prefix (j of k steps written). r = 0 is the copy control; r = 2 is the primary cell.

```text
Need start at Virun and move 8 times.
Move 1: Virun -> Rasur.
Move 2: Rasur -> Natan.
Move 3: Natan -> Neser.
Move 4: Neser -> Rebon.
Move 5: Rebon -> Zetov.
```

- Supplied state: `Zetov`; prompt-correct target s_k: `Boloz`
- Prompt tokens: 659

## HEADER, r = 8 (j = 0)

Task header only: no supplied progress (r = k).

```text
Need start at Virun and move 8 times.
```

- Supplied state: `Virun`; prompt-correct target s_k: `Boloz`
- Prompt tokens: 604

## STATE, r = 1 (j = 7)

Last correct intermediate state without the preceding steps. Competing explanation addressed: the depth effect depends on the written step history (pattern continuation, counting from 'Move i:' labels) rather than on the current state.

```text
Need start at Virun and move 8 times.
Done 7 of 8 moves. Now at Vefes.
```

- Supplied state: `Vefes`; prompt-correct target s_k: `Boloz`
- Prompt tokens: 618

## STATE, r = 2 (j = 6)

Last correct intermediate state without the preceding steps. Competing explanation addressed: the depth effect depends on the written step history (pattern continuation, counting from 'Move i:' labels) rather than on the current state.

```text
Need start at Virun and move 8 times.
Done 6 of 8 moves. Now at Levuv.
```

- Supplied state: `Levuv`; prompt-correct target s_k: `Boloz`
- Prompt tokens: 618

## WRONG, r = 1 (j = 7)

Deliberately incorrect intermediate state: the last step points to a decoy box D whose chain is disjoint from the true chain. Competing explanation addressed: apparent progress is recomputation from the prompt rather than advancing from the supplied state. Text-following answer = D advanced r hops; prompt-correct answer = s_k.

```text
Need start at Virun and move 8 times.
Move 1: Virun -> Rasur.
Move 2: Rasur -> Natan.
Move 3: Natan -> Neser.
Move 4: Neser -> Rebon.
Move 5: Rebon -> Zetov.
Move 6: Zetov -> Levuv.
Move 7: Levuv -> Bebos.
```

- Supplied state: `Bebos`; prompt-correct target s_k: `Boloz`; text-following target: `Dalun`
- Prompt tokens: 681

## WRONG, r = 2 (j = 6)

Deliberately incorrect intermediate state: the last step points to a decoy box D whose chain is disjoint from the true chain. Competing explanation addressed: apparent progress is recomputation from the prompt rather than advancing from the supplied state. Text-following answer = D advanced r hops; prompt-correct answer = s_k.

```text
Need start at Virun and move 8 times.
Move 1: Virun -> Rasur.
Move 2: Rasur -> Natan.
Move 3: Natan -> Neser.
Move 4: Neser -> Rebon.
Move 5: Rebon -> Zetov.
Move 6: Zetov -> Nuged.
```

- Supplied state: `Nuged`; prompt-correct target s_k: `Boloz`; text-following target: `Tenos`
- Prompt tokens: 670

## IRREL, r = 8 (j = 0)

Header + task-neutral lines with no box names or states, token-length matched (+-2) to FULL r = 2. Competing explanation addressed: effects come from thinking-block length or format (extra positions, filler computation) rather than from the supplied state.

```text
Need start at Virun and move 8 times.
Watch out for similar names.
Each move goes to the box that the card names.
Keep track of the move count.
One card per move.
Check each card against the list.
Follow each card carefully.
Do not skip any move.
Stay with the listed cards only.
Careful.
```

- Supplied state: `Virun`; prompt-correct target s_k: `Boloz`
- Prompt tokens: 670

## SELF (arm C2, secondary): the model's own pilot trace cut after hop 2

Source `pilot-v1-0000-k08`, generated at P = 1; k = 8, j = 2, r = 6. Last 400 characters of the prefix:

```text
We need solve chain from Box Kenef with 8 moves. Need parse graph. Need output final line exactly ANSWER: Box <name>. Need compute.

Let's restate relevant mappings:
Start Kenef -> Lipep (Kenef's card names Lipep).
Lipep -> Gelid.
```

Externally supplied prefixes (FULL, STATE, WRONG, IRREL, HEADER) test what internal depth does with reasoning text that *we* wrote; SELF prefixes test it on reasoning the model wrote itself. Claims are kept separate (protocol section 6).
