---
layout: post
title: "Agglomerative Clustering for NLP"
date: 2026-12-27
categories: [Machine Learning, NLP]
tags: [notes]
---

In the previous posts, we have learned about using methods in NLP to capture word choices and patterns across time periods. In this post, we will learn how to distinguish between different word usages through agglomerative clustering. Agglomerative clustering is one of the best approaches for drawing clusters in NLP because in tasks like word sense induction, topic discovery, or document grouping, we hardly know the senses or subtopics ahead of time. Agglomerative clustering avoids fixing k before seeing the data. In other methods, like k-means clustering, it is important to know the k value earlier, which makes it tedious to use in NLP. agglomerative clustering (AC) builds clusters bottom-up: each item starts as its own single item group, and the closest groups merge step-by-step until everything forms one tree.  The other reason for choosing AC is because it can be used to see how a general topic can split into different subtopics, or for broad sense splitting into different usages. A tree (dendrogram) can capture both these fine and coarse levels. More importantly, merge height on the vertical axis shows how similar or distant two groups were when they joined. We can pick a cut height (threshold) based on semantic coherence rather than blindly guessing a cluster count. 

- AC depends directly on the pairwise distance matrix, and text embeddings behave differently from generic tabular data. This makes choosing the right metric or misapplying a distance formula essential. When clustering text or context embeddings, we usually choose between cosine and Euclidean distance. Cosine distance (1-) focuses on vector direction and angle rather than magnitude, which works well for semantic embeddings, but cannot be used for variance-based linkages such as Ward (explained further in the next section). Cosine distance is also not a true metric. Euclidean distance is the classic default and satisfies metric properties cleanly, fitting into both variance and centroid geometry. However, on raw embeddings vector norms can reflect frequency or noise rather than semantic closeness. A clean balance in offered by L2normalizing vectors to unit length. On unit-norm vectors, Euclidean geometry aligns monotonically with angular similarity (since $$\Vert\mathbf{u} - \mathbf{v}\Vert_2^2 = 2(1 - \mathbf{u}^\top\mathbf{v})$$), letting us use Euclidean and Ward-style linkages without having to worry about raw magnitudes distort merges. 

> **Note:** A true metric is one that follows the triangle inequality property (along with 3 more properties). This is important for AC, because clustering groups together point based on the neighbourhood relationships. If a distance function violates the triangle inequality, neighbourhoods stop behaving like clean spatial regions. Two contexts (A and C) can both be close to a bridge context (B), yet have a larger cosine distance between themselves than the sum of their distances to B. This distinction is what makes Euclidean distance a true metric.

In agglomerative clustering, the pairwise distance tells us the distance between individual items, but as soon as a cluster has multiple occurrences, we need a way to lift point-to-point distances to cluster-to-cluster distances. Linkage is this merge rule that decides how far apart two clusters are once they contain more than one point. AC uses 4 different types of linkages:

1. Single Linkage: Measures the shortest distance between any two points across the two clusters. Because a single close pair can bring two clusters together, it can easily create chains when bridge contexts sit between two different senses.
2. Complete Linkage: Measures the farthest distance between any two points across the two clusters. This can result in a tight cluster, although it can split broader or gradually shifting context clouds.
3. Average linkage: Averages pairwise distances across all points in both clusters, resulting in a middle-ground behavior that is less jumpy than single linkage and less restrictive than complete linkage. 
4. Ward’s Linkage: Looks at cluster centers and minimizes the increase in within-cluster variance when merging two clusters. This results in balanced, compact groups provided that Euclidean distance metric is utilized.

Once we have built the dendrogram over token occurrences, context vectors or documents, the tree itself is just a nested hierarchy of all possible merges. Cutting the dendrogram is how we turn that tree into an actual partition of senses, subtopics or usages. Evaluating the clusters is how we check whether those clusters are coherent or just noise. 

There are two ways of cutting the dendrogram in NLP. First, the distance/linkage-height threshold cut where we draw a horizontal cut at a chosen merge height  and keep every merge formed below . Second, the target cluster count (k) cut where we walk down from the top of the tree and stop once there are k branches. Evaluation of the clusters can be done through silhouette score, dendrogram stability and subsampling. Whereas, to perform the qualitative and task level checks, we use centroid contexts, cluster size and singleton audit and diachronic sanity check. More about evaluation of the clusters will be discussed in the next post. 

Some practical caveats of using agglomerative clustering for NLP can be seen here:

- Memory and runtime grow fast on large token or document sets.
- High-dimensional spaces can create “hub” vectors that appear close to many unrelated items, distorting the bottom-up merges.
- Rare usages, noisy contexts or off-topic items stay as tiny leaves until high merge distances.

Taken together, pairing unit-normalized geometry with the right linkage with a sanity check gives an interpretable clustering hierarchy to explore word senses before committing to fixed cluster counts.
