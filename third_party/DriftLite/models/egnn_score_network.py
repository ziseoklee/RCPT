"""
EGNN (Equivariant Graph Neural Network) for score function estimation.

Translated from PyTorch to JAX/Flax while maintaining equivariance properties
and providing a common interface with other score networks.
"""

import jax.numpy as jnp
import flax.linen as nn
from typing import Optional, Tuple
from .common import TimeEmbedding


def create_edges(n_particles: int) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Create edge indices for a fully connected graph.

    Args:
        n_particles: Number of particles.

    Returns:
        A tuple of two arrays (rows, cols) representing edge indices.
        Each has shape (n_particles * (n_particles - 1),).
    """

    rows, cols = [], []
    for i in range(n_particles):
        for j in range(i + 1, n_particles):

            rows.extend([i, j])
            cols.extend([j, i])
    return jnp.array(rows), jnp.array(cols)


def unsorted_segment_sum(data: jnp.ndarray, segment_ids: jnp.ndarray, num_segments: int) -> jnp.ndarray:
    """Equivalent to TensorFlow's unsorted_segment_sum.

    This function is crucial for aggregation steps, like summing up all messages
    for a particular node. It corresponds to the Σⱼ part of the equations.

    Args:
        data: Data to be summed (e.g., messages), shape (n_elements, data_dim).
        segment_ids: Segment IDs for each element in data (e.g., node indices), shape (n_elements,).
        num_segments: Total number of segments (e.g., n_particles).

    Returns:
        Summed data, shape (num_segments, data_dim).
    """
    result = jnp.zeros((num_segments, data.shape[1]))

    return result.at[segment_ids].add(data)


class E_GCL(nn.Module):
    """Equivariant Graph Convolution Layer (E_GCL).

    This class implements a single EGNN layer, which updates node features and coordinates.
    """

    input_nf: int
    output_nf: int
    hidden_nf: int
    edges_in_d: int = 0
    attention: bool = False
    tanh: bool = False
    coords_range: float = 1.0
    norm_constant: float = 1.0

    def setup(self):


        self.edge_mlp = nn.Sequential([
            nn.Dense(self.hidden_nf),
            nn.swish,
            nn.Dense(self.hidden_nf),
            nn.swish,
        ])


        self.node_mlp = nn.Sequential([
            nn.Dense(self.hidden_nf),
            nn.swish,
            nn.Dense(self.output_nf),
        ])


        coord_layers = [
            nn.Dense(self.hidden_nf),
            nn.swish,
            nn.Dense(1, use_bias=False, kernel_init=lambda key, shape, dtype: nn.initializers.xavier_uniform()(key, shape, dtype) * 0.001),
        ]
        if self.tanh:
            coord_layers.append(nn.tanh)
        self.coord_mlp = nn.Sequential(coord_layers)


        if self.attention:
            self.att_mlp = nn.Sequential([
                nn.Dense(1),
                nn.sigmoid,
            ])

    def edge_model(self, source: jnp.ndarray, target: jnp.ndarray,
                   radial: jnp.ndarray, edge_attr: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        """
        Calculates messages mᵢⱼ.
        Corresponds to the formula: mᵢⱼ = φₑ(hᵢˡ, hⱼˡ, ||xᵢˡ - xⱼˡ||², aᵢⱼ)
        """


        if edge_attr is None:
            out = jnp.concatenate([source, target, radial], axis=1)
        else:
            out = jnp.concatenate([source, target, radial, edge_attr], axis=1)


        out = self.edge_mlp(out)


        if self.attention:
            att_val = self.att_mlp(out)
            out = out * att_val

        return out

    def node_model(self, x: jnp.ndarray, edge_index: Tuple[jnp.ndarray, jnp.ndarray],
                   edge_attr: jnp.ndarray) -> jnp.ndarray:
        """
        Updates node features hᵢ.
        Corresponds to the formulas:
        1. Message aggregation: mᵢ = Σⱼ≠ᵢ mᵢⱼ
        2. Node update: hᵢˡ⁺¹ = φₕ(hᵢˡ, mᵢ)
        """
        row, col = edge_index

        agg = unsorted_segment_sum(edge_attr, row, num_segments=x.shape[0])


        agg = jnp.concatenate([x, agg], axis=1)


        out = x + self.node_mlp(agg)
        return out

    def coord_model(self, coord: jnp.ndarray, edge_index: Tuple[jnp.ndarray, jnp.ndarray],
                    coord_diff: jnp.ndarray, edge_feat: jnp.ndarray) -> jnp.ndarray:
        """
        Updates coordinates xᵢ.
        Corresponds to the formula: xᵢˡ⁺¹ = xᵢˡ + C Σⱼ≠ᵢ (xᵢˡ - xⱼˡ) φₓ(mᵢⱼ)
        """
        row, col = edge_index


        if self.tanh:
            trans = coord_diff * self.coord_mlp(edge_feat) * self.coords_range
        else:
            trans = coord_diff * self.coord_mlp(edge_feat)


        agg = unsorted_segment_sum(trans, row, num_segments=coord.shape[0])


        coord = coord + agg
        return coord

    def __call__(self, h: jnp.ndarray, edge_index: Tuple[jnp.ndarray, jnp.ndarray],
                 coord: jnp.ndarray, edge_attr: Optional[jnp.ndarray] = None) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Forward pass that orchestrates the EGNN layer updates.
        """
        row, col = edge_index


        coord_diff_vec = coord[row] - coord[col]

        radial = jnp.sum(coord_diff_vec**2, axis=1, keepdims=True)


        norm = jnp.sqrt(radial + 1e-8)
        coord_diff = coord_diff_vec / (norm + self.norm_constant)


        edge_feat = self.edge_model(h[row], h[col], radial, edge_attr)


        coord = self.coord_model(coord, edge_index, coord_diff, edge_feat)


        h = self.node_model(h, edge_index, edge_feat)

        return h, coord


class EGNNScoreNetwork(nn.Module):
    """EGNN Score Network that stacks multiple E_GCL layers."""


    n_particles: int = 4
    n_dimension: int = 2
    hidden_nf: int = 128
    n_layers: int = 4
    time_embedding_dim: int = 128


    attention: bool = True
    tanh: bool = False
    coords_range: float = 15.0
    norm_constant: float = 1.0


    atom_type_embedding_dim: int = 0
    edges_in_d: int = 0

    def setup(self):
        """Initialize all components of the EGNN."""

        in_node_nf = self.time_embedding_dim + self.atom_type_embedding_dim


        self.time_embedding = TimeEmbedding(self.time_embedding_dim)


        self.embedding = nn.Dense(self.hidden_nf)

        self.embedding_out = nn.Dense(in_node_nf)


        coords_range_layer = self.coords_range / self.n_layers
        self.egnn_layers = [
            E_GCL(
                input_nf=self.hidden_nf,
                output_nf=self.hidden_nf,
                hidden_nf=self.hidden_nf,
                edges_in_d=self.edges_in_d,
                attention=self.attention,
                tanh=self.tanh,
                coords_range=coords_range_layer,
                norm_constant=self.norm_constant,
            ) for _ in range(self.n_layers)
        ]


        self.edge_indices = create_edges(self.n_particles)

    def __call__(self, s: jnp.ndarray, coords: jnp.ndarray) -> jnp.ndarray:
        """
        Full forward pass through the entire EGNN stack.

        Args:
            s: Time parameter, a scalar.
            coords: Input coordinates, shape (n_particles, n_dimension).

        Returns:
            The final updated coordinates (the estimated score), shape (n_particles, n_dimension).
        """

        coords = coords - jnp.mean(coords, axis=0, keepdims=True)


        time_emb = self.time_embedding(s)

        h = jnp.tile(time_emb[None, :], (self.n_particles, 1))


        if self.atom_type_embedding_dim > 0:
            atom_emb = jnp.zeros((self.n_particles, self.atom_type_embedding_dim))
            h = jnp.concatenate([h, atom_emb], axis=1)


        h = self.embedding(h)


        row, col = self.edge_indices
        edge_attr = jnp.sum((coords[row] - coords[col])**2, axis=1, keepdims=True)


        for layer in self.egnn_layers:


            h, coords = layer(h, self.edge_indices, coords, edge_attr)


        _ = self.embedding_out(h)

        coords_out = coords - jnp.mean(coords, axis=0, keepdims=True)

        return coords_out

    def __repr__(self):
        return f"EGNNScoreNetwork(n_particles={self.n_particles}, n_dimension={self.n_dimension}, hidden_nf={self.hidden_nf}, n_layers={self.n_layers}, time_embedding_dim={self.time_embedding_dim}, attention={self.attention}, tanh={self.tanh}, coords_range={self.coords_range}, norm_constant={self.norm_constant}, atom_type_embedding_dim={self.atom_type_embedding_dim}, edges_in_d={self.edges_in_d})"
