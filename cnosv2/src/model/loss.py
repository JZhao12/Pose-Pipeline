from torch import nn
import torch
from src.poses.utils import load_rotation_transform, convert_openCV_to_openGL_torch
import torch.nn.functional as F
from src.model.utils import BatchedData


class Similarity(nn.Module):
    def __init__(self, metric="cosine", chunk_size=64):
        super(Similarity, self).__init__()
        self.metric = metric
        self.chunk_size = chunk_size

    def forward(self, query, reference):
        query = F.normalize(query, dim=-1)
        reference = F.normalize(reference, dim=-1)
        similarity = F.cosine_similarity(query, reference, dim=-1)
        return similarity.clamp(min=0.0, max=1.0)


class PairwiseSimilarity(nn.Module):
    def __init__(self, metric="cosine", chunk_size=64):
        super(PairwiseSimilarity, self).__init__()
        self.metric = metric
        self.chunk_size = chunk_size

    def forward(self, query, reference):
        N_query = query.shape[0]
        N_objects, N_templates = reference.shape[0], reference.shape[1]
        if N_query == 0:
            return torch.zeros(
                (0, N_objects, N_templates),
                dtype=query.dtype,
                device=query.device,
            )
        queries = F.normalize(query, dim=-1)
        references = F.normalize(reference, dim=-1)

        if self.chunk_size is not None and N_query > self.chunk_size:
            chunks = []
            for start in range(0, N_query, self.chunk_size):
                q_chunk = queries[start : start + self.chunk_size]
                chunks.append(torch.einsum("qd,otd->qot", q_chunk, references))
            similarity = torch.cat(chunks, dim=0)
        else:
            similarity = torch.einsum("qd,otd->qot", queries, references)
        return similarity.clamp(min=0.0, max=1.0)
