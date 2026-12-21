# ParaNet interview questions and answers

Answers are grounded in what the code does and what the training runs showed. Questions 8, 29 and 30 rest on explanations that have not been verified, so present those as hypotheses.

## Project overview

**1. Describe the project in a minute. What problem does it solve?**
ParaNet is a from-scratch implementation of the three main ways to distribute neural-network training: data, pipeline and expert parallelism. It uses only NumPy and MPI and trains MLPs on MNIST. The goal is to show the mechanics that frameworks hide; it is not a way to train faster.

**2. Why NumPy and MPI instead of PyTorch?**
PyTorch hides backprop, gradient synchronisation and message passing. Writing them by hand shows exactly what is sent, when, and why the result stays correct.

**3. What was the hardest part to get right?**
Making the distributed Mixture of Experts match the single-process one exactly, including which tokens get dropped at capacity. A second trap was data types: dividing a float32 array by `np.sqrt(int)` silently produces float64, which breaks MPI buffer sizes, so weights are cast after the divide.

**4. How do you know it is correct?**
Two checks. An equivalence test compares the distributed MoE with a single-process MoE on outputs and all gradients; the largest difference is about 2e-7. Every training run also ends by hashing the weights and asserting all data-parallel replicas are identical.

## Backpropagation and the NN library

**5. How does a `Linear` layer compute its gradients by hand?**
Given the upstream gradient `dout`, the input gradient is `dout @ W`, the weight gradient is `dout.T @ input`, and the bias gradient is `dout` summed over the batch.

**6. Why does each layer cache its input during forward?**
The backward pass needs it to compute the weight gradient. The cache is keyed by microbatch id, so a pipeline stage can hold several microbatches' inputs at once and match each backward to the right one.

**7. Why accumulate gradients instead of overwriting?**
One optimizer step covers several microbatches. Each backward adds its contribution, and gradients are zeroed only at the start of the next batch.

**8. You use MSE loss on softmax outputs. Why not cross-entropy?**
Cross-entropy is the better choice for classification. MSE on softmax gives small gradients when the outputs are confidently wrong or near uniform. That probably explains the plateau near 21% accuracy for several epochs, though I have not tested it by swapping the loss.

**9. How is the softmax gradient computed without the full Jacobian?**
With softmax output `s` and upstream gradient `g`, the result per row is `s*g − s*sum(s*g)`. That is the Jacobian-vector product written directly, so the matrix is never built.

## Data parallelism

**10. How does data-parallel training work here?**
Every process holds a full copy of the model and takes every Nth row of the batch. Each computes gradients on its slice, the gradients are summed across processes with an MPI all-reduce, and every process takes the same optimizer step.

**11. Why sum gradients instead of averaging?**
The loss gradient is divided by the global batch size, not the local one. Each process therefore computes its share of the full gradient, and the shares add up to the whole.

**12. How do replicas start with identical weights without communicating?**
Each `Linear` layer seeds its random generator from its own input and output sizes, so every process generates the same weights independently.

**13. What does "interleaving communication and computation" mean?**
On the last backward pass of a batch, a non-blocking all-reduce starts for each layer's gradient as soon as it is computed. Backprop continues into earlier layers while those messages travel, and the code waits for all of them at the end.

**14. How does PyTorch's DistributedDataParallel improve on one all-reduce per parameter?**
It groups parameters into buckets and reduces a whole bucket in one message. That cuts per-message overhead, which matters when parameters are small.

**15. All-reduce versus a parameter server?**
All-reduce is synchronous and has no central node, so every worker sees the same gradient, but the slowest worker sets the pace. A parameter server lets workers update asynchronously, at the cost of stale gradients and a central bottleneck.

## Pipeline parallelism

**16. When would you choose pipeline over data parallelism?**
When the model does not fit on one device. Data parallelism needs a full copy per device; pipeline parallelism puts a different block of layers on each device.

**17. Explain the naive schedule versus GPipe.**
Naive sends one microbatch all the way forward and back before starting the next, so only one stage works at a time. GPipe runs all microbatches forward and then all backward in reverse order, so stages work on different microbatches at the same time.

**18. What is the "bubble" in GPipe, and how do you shrink it?**
It is the idle time while the pipeline fills and drains. With S stages and M microbatches the idle fraction is roughly (S − 1) / (M + S − 1), so more microbatches shrink it.

**19. What is GPipe's memory cost?**
Each stage must keep the cached activations of every microbatch until the backward phase, so memory grows with the number of microbatches.

**20. How does PipeDream-Flush improve on that?**
It alternates one forward with one backward once the pipeline is full. The number of microbatches a stage holds is then bounded by the pipeline depth, not the microbatch count. It is not implemented in this project.

**21. Your sends and receives are blocking. What can go wrong?**
Deadlock. If one stage waits to receive while its neighbour is also waiting, both hang, so each stage's instruction list must mirror its neighbours'. A barrier at the start of each batch keeps the stages aligned.

## Mixture of Experts and expert parallelism

**22. What is a Mixture of Experts and why use one?**
The layer holds several sub-networks and a router that sends each input to a few of them. The model gains capacity from many experts while each input pays the compute of only a few.

**23. How does top-k routing work, and how do gradients reach the router?**
The router scores every expert, a softmax turns scores into gates, the top-k gates are kept and renormalised, and expert outputs are blended with those weights. Gradients reach the router only through the selected gates, back through the renormalisation and the softmax.

**24. What is router collapse and how do you prevent it?**
The router learns to send nearly everything to a few experts, leaving the rest untrained. An auxiliary load-balancing loss penalises uneven usage: here it is the sum over experts of the fraction of tokens routed times the mean gate probability, scaled by a small coefficient.

**25. What is the capacity factor?**
It sets a per-expert token cap: `capacity_factor × tokens × k / experts`, rounded up. Tokens over the cap are dropped for that expert, which bounds each expert's memory and compute.

**26. How are experts distributed, and what is exchanged?**
Expert `e` lives on process `e % ep_size`. Forward sends tokens and their local expert ids out and brings expert outputs back; backward sends output gradients out and brings input gradients back. Each exchange is a variable-size all-to-all preceded by an exchange of counts.

**27. Which gradients are synchronised across the expert group?**
The router is replicated, so its gradients are summed inside the MoE backward. Experts each live on one process, so they are not summed across that group. The dense layers around the MoE are replicated on both axes and get both the data and expert reductions, done one after the other to avoid two in-place operations on the same buffer.

**28. Why compute capacity from the global token count and use a stable sort?**
Both keep the distributed version identical to the single-process one. Global capacity makes the drop threshold the same, and a stable sort breaks ties between equal gate scores the same way on every process.

## Results and limitations

**29. You got about 1.5× speedup on 4 processes. Why not 4×?**
The run took 77.8s against 115.6s. I have not profiled it, but the likely reasons are that the layers are tiny, so message overhead is a large share of the time, and that two pipeline stages spend part of each batch waiting on each other. All processes also share one machine, and NumPy may already use several cores in the sequential run.

**30. The distributed run reached 87.66% and the sequential 88.92%. Why not identical?**
I have not diagnosed it. They match at epoch 0 and drift from epoch 1 onward. Floating-point summation order is one possible cause, since gradients are added in a different order, but I would confirm that by comparing weights after a single step before claiming it.

**31. What would break on a real multi-machine cluster?**
One all-reduce per parameter and blocking sends would be slow over a real network. Every process loads the whole dataset, and there is no checkpointing or recovery if a process dies. The process groups are also built by rank arithmetic, not by actual machine topology.

**32. What would you add next?**
Cross-entropy loss, PipeDream-Flush, gradient bucketing, non-blocking pipeline sends, and a test that compares sequential and distributed training step by step.

## Broader questions

**33. Synchronous versus asynchronous SGD?**
Synchronous waits for every worker's gradient before each step, so it behaves like large-batch SGD but is paced by the slowest worker. Asynchronous lets workers apply updates as they finish, which uses hardware better but applies gradients computed on old weights. This project is fully synchronous.

**34. How does batch size interact with learning rate when you add workers?**
If adding workers increases the global batch, the common practice is to scale the learning rate up roughly in proportion, with a warm-up period. In this project the global batch is fixed at 128 and split among workers, so the learning rate stays the same.

**35. What are tensor parallelism and ZeRO/FSDP, and how do they differ from this?**
Tensor parallelism splits a single layer's weight matrices across devices, whereas pipeline parallelism splits between layers. ZeRO and FSDP are data-parallel schemes that shard parameters, gradients and optimizer state across workers so that no worker holds a full copy. This project implements neither.

**36. How do large MoE models handle expert load imbalance in practice?**
The common tools are the ones used here: an auxiliary balancing loss and a capacity limit. Published systems add others, such as noise in the routing scores and letting overflow tokens skip the layer through the residual connection.
