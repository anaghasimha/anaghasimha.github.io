---
layout: post
title: "Orthogonal Procrustes for Aligning Embedding Spaces"
date: 2026-11-29
tags: [notes]
---


Now that we have learnt how to use Skip-gram with Negative Sampling to build embedding spaces, let’s understand how to use two different embedding spaces to analyse diachronic semantic drift. Two embedding models built across different time periods, sub-corpora, or languages can learn similar neighbourhoods yet still output completely different coordinates for the same words. This can be due to stochastic initialization and rotational/symmetry properties of the training model. This means that each embedding space sits in its own random coordinate orientation. But different numbers do not equal semantic drift, which is why we need to put the spaces into a shared coordinate frame before measuring semantic drift. Orthogonal Procrustes does just that.

Let’s understand this through an example. Suppose we take the word “coffee” from 1950 and “coffee” from 2026 and analyze their embedding spaces.

$$\mathbf{w}_{\text{coffee}}^{(1950)} = \begin{pmatrix} 0.80 \\ -0.20 \\ 0.10 \end{pmatrix}$$

**2026 embedding for "coffee":**

$$\mathbf{w}_{\text{coffee}}^{(2026)} = \begin{pmatrix} -0.20 \\ 0.80 \\ 0.10 \end{pmatrix}$$

The embeddings for “coffee” are different across both time periods, but that does not mean the meaning of “coffee” has changed.


The reason for using Orthogonal Procrustes is that orthogonality gives a rigid transformation that preserves inner products, angles/cosine similarity, norms, and pairwise distances, as opposed to OLS, which stretches, shrinks, and shears as vector values change. Let’s consider a simple example of why OLS does a poor job of aligning spaces.

The unconstrained OLS normal equation is:

$$\hat{A}_{\text{OLS}} = Y X^T (X X^T)^{-1}$$

where $Y X^T$ captures how directions in $X$ align with directions in $Y$, and $(X X^T)^{-1}$ scales and re-weights along the directions of variance in $X$.

Suppose in **Space $X$** (source), we have two anchor words:

* $\mathbf{x}_1 = \begin{pmatrix} 1 \\ 0 \end{pmatrix}$
* $\mathbf{x}_2 = \begin{pmatrix} 0 \\ 1 \end{pmatrix}$

So:

$$X = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}, \quad X X^T = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$$

Now look at how **Space $Y$** (target) behaves under three different scenarios for the anchor words:

### Case A: Stretching

Suppose in Space $Y$, the first anchor maps to $(2, 0)$ (stretched along $x$) while the second stays at $(0, 1)$:

$$Y = \begin{pmatrix} 2 & 0 \\ 0 & 1 \end{pmatrix}$$

Plug into $\hat{A}_{\text{OLS}} = Y X^T (X X^T)^{-1}$:

$$\hat{A}_{\text{OLS}} = \begin{pmatrix} 2 & 0 \\ 0 & 1 \end{pmatrix} \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}^{-1} = \begin{pmatrix} 2 & 0 \\ 0 & 1 \end{pmatrix}$$

Here, the diagonal entry $2$ stretches the first coordinate by $2\times$. Any vector mapped with $\hat{A}_{\text{OLS}}$ gets pulled out along that axis.

### Case B: Shrinking

Now suppose in Space $Y$, the first anchor maps to $(0.5, 0)$ and the second to $(0, 0.5)$:

$$Y = \begin{pmatrix} 0.5 & 0 \\ 0 & 0.5 \end{pmatrix}$$

Then:

$$\hat{A}_{\text{OLS}} = \begin{pmatrix} 0.5 & 0 \\ 0 & 0.5 \end{pmatrix}$$

Here, every vector's length is shrunk to half its size ($\|\hat{A}_{\text{OLS}} \mathbf{x}\|_2 = 0.5 \|\mathbf{x}\|_2$). If a word in $Y$ already had a smaller norm due to lower frequency or noisy estimation, OLS can compress that direction even further.

### Case C: Shearing (Slanting / Changing Angles)

Now suppose in Space $Y$, $\mathbf{x}_1 = (1, 0)$ maps to $(1, 0.4)$ while $\mathbf{x}_2 = (0, 1)$ stays at $(0, 1)$:

$$Y = \begin{pmatrix} 1 & 0 \\ 0.4 & 1 \end{pmatrix}$$

Then:

$$\hat{A}_{\text{OLS}} = \begin{pmatrix} 1 & 0 \\ 0.4 & 1 \end{pmatrix}$$

Watch what this off-diagonal entry ($0.4$) does to a vector like $\mathbf{v} = \begin{pmatrix} 1 \\ 0 \end{pmatrix}$:

$$\hat{A}_{\text{OLS}} \begin{pmatrix} 1 \\ 0 \end{pmatrix} = \begin{pmatrix} 1 \\ 0.4 \end{pmatrix}$$

Orthogonal Procrustes avoids all three distortions by restricting the matrix to $Q^T Q = I$, which forces pure rotation/reflection while leaving lengths and angles untouched.


The optimization formula for Orthogonal Procrustes is given by:

$$\min_{Q \in \mathbb{R}^{d \times d}} \| Q X - Y \|_F^2 \quad \text{subject to} \quad Q^T Q = I$$

Instead of inverting $X X^T$ like OLS does, the formula above can be solved using Singular Value Decomposition. The use of SVD for Orthogonal Procrustes is discussed in this section.

Any real matrix $M$ can be factored into three pieces. Here, $M = Y X^T$ is the matrix being decomposed:

$$M = U \Sigma V^T$$

* $V^T$ takes the input space and rotates it so its principal directions line up cleanly.
* $\Sigma$ is a diagonal matrix that contains non-negative numbers called singular values. Each singular value tells how much the transformation stretches/shrinks along those orthogonal directions.
* $U$ takes the scaled result and orients it in the direction of the target coordinate system.

$U$ and $V$ are used here specifically because they are orthogonal, i.e., $U^T U = I$ and $V^T V = I$. So $U$ and $V^T$ are rigid, and only $\Sigma$ is responsible for stretching/shrinking the matrix $M$. Since an orthogonal matrix cannot stretch along axes, $\Sigma$ is effectively replaced with the identity matrix $I$:

$$\hat{Q} = U \cdot I \cdot V^T = U V^T$$

To check if $U V^T$ is orthogonal, $\hat{Q}^T \hat{Q}$ should be equal to $I$:

$$\hat{Q}^T \hat{Q} = (U V^T)^T (U V^T) = V U^T U V^T = V (U^T U) V^T = V I V^T = V V^T = I$$

To sum up, Orthogonal Procrustes simply throws away the stretching part $\Sigma$ and keeps the rigid part $U V^T$.


Orthogonal Procrustes still carries certain assumptions that are worth keeping in mind:

1. Procrustes aligns one space to another based on shared anchor words that remain stable throughout these spaces. If these anchor words have noisy estimates or if they shift even slightly, the estimated rotation $\hat{Q}$ can change, affecting further comparisons.
2. An orthogonal matrix covers both rotations ($\det(Q) = +1$) and reflections ($\det(Q) = -1$). The angles and norms are preserved either way, but enforcing $\det(Q) = +1$ ensures a pure rotation for orientation.
3. If vocabulary, corpus size, or domain structure changes sharply across time, then every discrepancy cannot be answered by alignment alone.


Through this chapter, we learn how to align different word embedding spaces that were created by Skip-gram with Negative Sampling, the reason for choosing Orthogonal Procrustes along with a mathematical analysis, as well as some caveats of using Orthogonal Procrustes.
