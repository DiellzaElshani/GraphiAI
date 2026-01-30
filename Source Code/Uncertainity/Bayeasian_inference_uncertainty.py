

import os
import json
import numpy as np
import torch
import torch.nn as nn
import ifcopenshell
import ifcopenshell.geom
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from sklearn.neighbors import NearestNeighbors
import networkx as nx


# ============================================================================
# GNN MODEL
# ============================================================================

class MissingElementGNN(nn.Module):
    
    
    def __init__(self, in_dim, hidden_dim, out_type_dim, out_geom_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.type_head = nn.Linear(hidden_dim, out_type_dim)
        self.geom_head = nn.Linear(hidden_dim, out_geom_dim)

    def forward(self, x, edge_index):
        h = self.conv1(x, edge_index).relu()
        h = self.conv2(h, edge_index).relu()
        return h

    def predict_type(self, h):
        return self.type_head(h)

    def predict_geometry(self, h):
        return self.geom_head(h)

    def save(self, path):
        torch.save(self.state_dict(), path)

    @staticmethod
    def load(path, in_dim, hidden_dim, out_type_dim, out_geom_dim):
        model = MissingElementGNN(in_dim, hidden_dim, out_type_dim, out_geom_dim)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        return model


# ============================================================================
# GRAPH BUILDER 
# ============================================================================

def make_ifc_settings():

    s = ifcopenshell.geom.settings()
    s.set(s.USE_WORLD_COORDS, True)
    return s


def safe_create_shape(settings, element):

    try:
        shape = ifcopenshell.geom.create_shape(settings, element)
        geom = shape.geometry
        verts = np.array(geom.verts, dtype=float).reshape(-1, 3)
        faces = np.array(geom.faces, dtype=int).reshape(-1, 3)
        return verts, faces
    except Exception as e:
        return None, None


def normalize_element_type(element_type: str) -> str:
    """Normalize IFC element types to base types"""
    type_mapping = {
        'IfcWallStandardCase': 'IfcWall',
        'IfcSlabElementedCase': 'IfcSlab',
        'IfcSlabStandardCase': 'IfcSlab',
        'IfcDoorStandardCase': 'IfcDoor',
        'IfcWindowStandardCase': 'IfcWindow',
        'IfcColumnStandardCase': 'IfcColumn',
        'IfcBeamStandardCase': 'IfcBeam',
    }
    return type_mapping.get(element_type, element_type)


def extract_features_from_element(element, settings):
    """Extract features from IFC element"""
    verts, faces = safe_create_shape(settings, element)
    
    if verts is None or len(verts) == 0:
        centroid = np.zeros(3)
        bbox = np.zeros(6)
    else:
        centroid = verts.mean(axis=0)
        mn = verts.min(axis=0)
        mx = verts.max(axis=0)
        bbox = np.concatenate([mn, mx])

    type_map = {"IfcWall": 0, "IfcSlab": 1, "IfcColumn": 2, "IfcBeam": 3, "IfcDoor": 4, "IfcWindow": 5}
    normalized_type = normalize_element_type(element.is_a())
    type_id = type_map.get(normalized_type, -1)

    feat = np.concatenate([centroid, bbox, [type_id]]).astype(float)
    return feat, verts, faces


def build_graph(ifc_path, classes=("IfcWall", "IfcSlab", "IfcColumn", "IfcBeam", "IfcWindow", "IfcDoor")):
    settings = make_ifc_settings()
    ifc = ifcopenshell.open(ifc_path)
    elements = []
    
    for cls in classes:
        elements += ifc.by_type(cls)

    id_to_idx = {}
    feats = []
    elems_for_index = []

    for idx, el in enumerate(elements):
        id_to_idx[el.GlobalId] = idx
        feat, verts, faces = extract_features_from_element(el, settings)
        feats.append(feat)
        elems_for_index.append((el, verts, faces))

    # Build semantic adjacency graph
    G = nx.Graph()
    for idx in range(len(elements)):
        G.add_node(idx)

    for rel in ifc.by_type("IfcRelConnectsElements"):
        try:
            relating = getattr(rel, "RelatingElement", None)
            related = getattr(rel, "RelatedElement", None) or getattr(rel, "RelatedElements", None)
            related_list = related if isinstance(related, (list, tuple)) else ([related] if related is not None else [])
            
            if relating is not None and hasattr(relating, "GlobalId"):
                a = id_to_idx.get(relating.GlobalId)
                for r in related_list:
                    if r is None: continue
                    if hasattr(r, "GlobalId"):
                        b = id_to_idx.get(r.GlobalId)
                        if a is not None and b is not None:
                            G.add_edge(a, b)
        except Exception:
            continue

    if len(feats) == 0:
        X = torch.empty((0, 10), dtype=torch.float)
    else:
        X = torch.tensor(np.vstack(feats), dtype=torch.float)

    if G.number_of_edges() == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(list(G.edges)).t().contiguous()

    data = Data(x=X, edge_index=edge_index)
    data._elems = elems_for_index
    data._graph = G
    return data, elements


# ============================================================================
# SEMANTIC SEQUENCE LIBRARY 
# ============================================================================

class SemanticSequenceLibraryBuilder:
    """Extract element relationships from IFC using SEMANTIC relationships"""
    
    def __init__(self, element_types: Tuple[str, ...]):
        self.element_types = element_types
        
        # Track different relationship types separately
        self.void_relationships = Counter()  # Wall → Door/Window
        self.connection_relationships = Counter()  # Explicit IFC connections
        self.geometric_connections = Counter()  # Geometric proximity connections
        self.spatial_containment = Counter()  # Storey contains elements
        
        # Combined counter for overall statistics
        self.all_relationships = Counter()
        
        self.files_processed = 0
        self.relationships_extracted = 0

    def extract_from_ifc(self, ifc_path: str) -> bool:
        """Extract semantic relationships from single IFC file"""
        try:
            ifc = ifcopenshell.open(ifc_path)
        except Exception:
            return False

        # Build element index with geometry
        elem_id_to_type = {}
        elem_id_to_geom = {}
        type_counts = Counter()
        
        settings = make_ifc_settings()
        
        for elem_class in self.element_types:
            for elem in ifc.by_type(elem_class):
                normalized_type = normalize_element_type(elem.is_a())
                elem_id_to_type[elem.GlobalId] = normalized_type
                type_counts[normalized_type] += 1
                
                # Extract centroid for geometric proximity
                try:
                    shape = ifcopenshell.geom.create_shape(settings, elem)
                    geom = shape.geometry
                    verts = np.array(geom.verts, dtype=float).reshape(-1, 3)
                    if len(verts) > 0:
                        centroid = verts.mean(axis=0)
                        bbox_min = verts.min(axis=0)
                        bbox_max = verts.max(axis=0)
                        elem_id_to_geom[elem.GlobalId] = {
                            'type': normalized_type,
                            'centroid': centroid,
                            'bbox_min': bbox_min,
                            'bbox_max': bbox_max,
                            'elem': elem
                        }
                except:
                    pass

        # Show what elements were found in this file
        if sum(type_counts.values()) == 0:
            return False
            
        relationships_found = 0

        # 1. Extract VOID relationships (Wall → Door/Window)
        for rel in ifc.by_type("IfcRelVoidsElement"):
            try:
                relating = rel.RelatingBuildingElement
                opening = rel.RelatedOpeningElement
                
                if hasattr(relating, 'GlobalId') and relating.GlobalId in elem_id_to_type:
                    wall_type = elem_id_to_type[relating.GlobalId]
                    
                    for fill_rel in ifc.by_type("IfcRelFillsElement"):
                        if fill_rel.RelatingOpeningElement == opening:
                            filling = fill_rel.RelatedBuildingElement
                            if hasattr(filling, 'GlobalId') and filling.GlobalId in elem_id_to_type:
                                filling_type = elem_id_to_type[filling.GlobalId]
                                
                                self.void_relationships[(wall_type, filling_type)] += 1
                                self.all_relationships[(wall_type, filling_type)] += 1
                                relationships_found += 1
            except Exception:
                continue

        # 2. Extract CONNECTION relationships 
        for rel in ifc.by_type("IfcRelConnectsElements"):
            try:
                relating = getattr(rel, "RelatingElement", None)
                related = getattr(rel, "RelatedElement", None) or getattr(rel, "RelatedElements", None)
                related_list = related if isinstance(related, (list, tuple)) else ([related] if related is not None else [])
                
                if relating and hasattr(relating, 'GlobalId') and relating.GlobalId in elem_id_to_type:
                    relating_type = elem_id_to_type[relating.GlobalId]
                    
                    for rel_elem in related_list:
                        if rel_elem and hasattr(rel_elem, 'GlobalId') and rel_elem.GlobalId in elem_id_to_type:
                            related_type = elem_id_to_type[rel_elem.GlobalId]
                            
                            self.connection_relationships[(relating_type, related_type)] += 1
                            self.connection_relationships[(related_type, relating_type)] += 1
                            self.all_relationships[(relating_type, related_type)] += 1
                            self.all_relationships[(related_type, relating_type)] += 1
                            relationships_found += 1
            except Exception:
                continue

        # 3. Extract SPATIAL CONTAINMENT
        for rel in ifc.by_type("IfcRelContainedInSpatialStructure"):
            try:
                container = rel.RelatingStructure
                elements = rel.RelatedElements
                
                space_types = []
                for elem in elements:
                    if hasattr(elem, 'GlobalId') and elem.GlobalId in elem_id_to_type:
                        space_types.append(elem_id_to_type[elem.GlobalId])
                
                for i, type1 in enumerate(space_types):
                    for type2 in space_types[i+1:]:
                        self.spatial_containment[(type1, type2)] += 1
                        self.spatial_containment[(type2, type1)] += 1
                        relationships_found += 1
            except Exception:
                continue

        # 4. GEOMETRIC PROXIMITY for structural connections
        # This detects Column-Slab, Column-Beam, Beam-Slab connections
        
        structural_types = ['IfcColumn', 'IfcBeam', 'IfcSlab']
        
        for gid1, geom1 in elem_id_to_geom.items():
            if geom1['type'] not in structural_types:
                continue
                
            for gid2, geom2 in elem_id_to_geom.items():
                if gid1 >= gid2:  # Avoid duplicates
                    continue
                if geom2['type'] not in structural_types:
                    continue
                
                
                type1, type2 = geom1['type'], geom2['type']
                
                # Column-Slab: Check vertical proximity
                if (type1 == 'IfcColumn' and type2 == 'IfcSlab') or \
                   (type1 == 'IfcSlab' and type2 == 'IfcColumn'):
                    
                    # Check if column top/bottom aligns with slab
                    col_data = geom1 if type1 == 'IfcColumn' else geom2
                    slab_data = geom1 if type1 == 'IfcSlab' else geom2
                    
                    # Check Z-axis alignment (vertical proximity)
                    col_z_range = [col_data['bbox_min'][2], col_data['bbox_max'][2]]
                    slab_z_range = [slab_data['bbox_min'][2], slab_data['bbox_max'][2]]
                    
                    # Check if slab is at column top or bottom (within 0.5m)
                    if abs(col_z_range[1] - slab_z_range[0]) < 0.5 or \
                       abs(col_z_range[0] - slab_z_range[1]) < 0.5:
                        
                        # Check horizontal proximity (within 2m)
                        horizontal_dist = np.linalg.norm(
                            col_data['centroid'][:2] - slab_data['centroid'][:2]
                        )
                        
                        if horizontal_dist < 2.0:
                            self.geometric_connections[(type1, type2)] += 1
                            self.geometric_connections[(type2, type1)] += 1
                            self.connection_relationships[(type1, type2)] += 1
                            self.connection_relationships[(type2, type1)] += 1
                            self.all_relationships[(type1, type2)] += 1
                            self.all_relationships[(type2, type1)] += 1
                            relationships_found += 1
                
                # Column-Beam: Check if beam rests on column
                elif (type1 == 'IfcColumn' and type2 == 'IfcBeam') or \
                     (type1 == 'IfcBeam' and type2 == 'IfcColumn'):
                    
                    col_data = geom1 if type1 == 'IfcColumn' else geom2
                    beam_data = geom1 if type1 == 'IfcBeam' else geom2
                    
                    # Check if beam is at column height (within 0.5m)
                    if abs(col_data['bbox_max'][2] - beam_data['centroid'][2]) < 0.5 or \
                       abs(col_data['centroid'][2] - beam_data['centroid'][2]) < 0.5:
                        
                        # Check horizontal proximity
                        horizontal_dist = np.linalg.norm(
                            col_data['centroid'][:2] - beam_data['centroid'][:2]
                        )
                        
                        if horizontal_dist < 1.5:
                            self.geometric_connections[(type1, type2)] += 1
                            self.geometric_connections[(type2, type1)] += 1
                            self.connection_relationships[(type1, type2)] += 1
                            self.connection_relationships[(type2, type1)] += 1
                            self.all_relationships[(type1, type2)] += 1
                            self.all_relationships[(type2, type1)] += 1
                            relationships_found += 1
                
                # Beam-Slab: Check if slab rests on beam
                elif (type1 == 'IfcBeam' and type2 == 'IfcSlab') or \
                     (type1 == 'IfcSlab' and type2 == 'IfcBeam'):
                    
                    beam_data = geom1 if type1 == 'IfcBeam' else geom2
                    slab_data = geom1 if type1 == 'IfcSlab' else geom2
                    
                    # Check if slab is above beam (within 0.3m)
                    if abs(beam_data['bbox_max'][2] - slab_data['bbox_min'][2]) < 0.3:
                        
                        # Check if they overlap horizontally
                        beam_center = beam_data['centroid'][:2]
                        slab_center = slab_data['centroid'][:2]
                        dist = np.linalg.norm(beam_center - slab_center)
                        
                        if dist < 3.0:
                            self.geometric_connections[(type1, type2)] += 1
                            self.geometric_connections[(type2, type1)] += 1
                            self.connection_relationships[(type1, type2)] += 1
                            self.connection_relationships[(type2, type1)] += 1
                            self.all_relationships[(type1, type2)] += 1
                            self.all_relationships[(type2, type1)] += 1
                            relationships_found += 1

        self.relationships_extracted += relationships_found
        return relationships_found > 0

    def build_from_library(self, library_dir: str, verbose: bool = True) -> bool:
        """Extract relationships from all IFC files in directory"""
        if verbose:
            print(f"\n[Extracting SEMANTIC relationships from {library_dir}]")

        ifc_files = []
        for root, dirs, files in os.walk(library_dir):
            for file in files:
                if file.endswith('.ifc'):
                    ifc_files.append(os.path.join(root, file))

        if not ifc_files:
            print(f" No IFC files found")
            return False

        if verbose:
            print(f"Found {len(ifc_files)} IFC files\n")

        for i, ifc_path in enumerate(ifc_files):
            if verbose:
                print(f"  [{i+1:3d}/{len(ifc_files)}] {os.path.basename(ifc_path):50s}", end="")
            
            if self.extract_from_ifc(ifc_path):
                self.files_processed += 1
                if verbose:
                    print(" ✓")
            else:
                if verbose:
                    print(" ✗")

        if verbose:
            print(f"\n✓ {self.files_processed} files processed")
            print(f"✓ {self.relationships_extracted} semantic relationships extracted")
            
            # Show element type distribution
            print("\n" + "-"*80)
            print("Element Distribution Across Library:")
            print("-"*80)
            elem_counts = Counter()
            for (from_type, to_type), count in self.all_relationships.items():
                elem_counts[from_type] += count
                elem_counts[to_type] += count
            
            if elem_counts:
                for elem_type, count in sorted(elem_counts.items(), key=lambda x: x[1], reverse=True):
                    print(f"  {elem_type:15}: {count:6d} relationship instances")
            else:
                print("   No elements found in relationships!")
            print("-"*80 + "\n")
            
            self._print_relationship_stats()

        return self.files_processed > 0

    def _print_relationship_stats(self):
        """Print statistics about extracted relationships"""
        print("\n" + "="*80)
        print("RELATIONSHIP EXTRACTION STATISTICS")
        print("="*80)
        
        # Count by element type
        type_counter = Counter()
        for (from_type, to_type), count in self.void_relationships.items():
            type_counter[from_type] += count
            type_counter[to_type] += count
        for (from_type, to_type), count in self.connection_relationships.items():
            type_counter[from_type] += count
            type_counter[to_type] += count
        
        print("\nElement Types Found:")
        for elem_type, count in sorted(type_counter.items(), key=lambda x: x[1], reverse=True):
            print(f"  {elem_type:15}: {count:5d} relationships")
        
        print("\n" + "-"*80)
        print("1. VOID Relationships (Wall/Slab → Door/Window)")
        print("-"*80)
        if self.void_relationships:
            for (from_type, to_type), count in sorted(self.void_relationships.items(), 
                                                      key=lambda x: x[1], reverse=True):
                print(f"   {from_type:15} → {to_type:15}: {count:4d}")
        else:
            print("   ✗ None found")
        
        print("\n" + "-"*80)
        print("2. STRUCTURAL Connections (IfcRelConnectsElements)")
        print("-"*80)
        if self.connection_relationships:
            explicit_only = {k: v for k, v in self.connection_relationships.items() 
                           if k not in self.geometric_connections}
            if explicit_only:
                for (from_type, to_type), count in sorted(explicit_only.items(), 
                                                          key=lambda x: x[1], reverse=True):
                    print(f"   {from_type:15} ↔ {to_type:15}: {count:4d} (explicit)")
            else:
                print("   ✗ No explicit IFC connections found")
        else:
            print("   ✗ None found")
        
        print("\n" + "-"*80)
        print("3. GEOMETRIC Connections (Proximity-based)")
        print("-"*80)
        if self.geometric_connections:
            for (from_type, to_type), count in sorted(self.geometric_connections.items(), 
                                                      key=lambda x: x[1], reverse=True):
                print(f"   {from_type:15} ↔ {to_type:15}: {count:4d} (geometric)")
        else:
            print("   ✗ None found")
        
        print("\n" + "-"*80)
        print("4. SPATIAL Containment (Same storey/space)")
        print("-"*80)
        if self.spatial_containment:
            # Show top 15
            for (from_type, to_type), count in sorted(self.spatial_containment.items(), 
                                                      key=lambda x: x[1], reverse=True)[:15]:
                print(f"   {from_type:15} ~ {to_type:15}: {count:4d}")
        else:
            print("    None found")
        
        print("\n" + "="*80 + "\n")

    def get_sequence_priors(self) -> Dict[Tuple[str, str], float]:

        # Weighted combination
        weighted_relationships = Counter()
        
        for (from_type, to_type), count in self.void_relationships.items():
            weighted_relationships[(from_type, to_type)] += count * 3.0
        
        for (from_type, to_type), count in self.connection_relationships.items():
            weighted_relationships[(from_type, to_type)] += count * 1.0
        
        for (from_type, to_type), count in self.spatial_containment.items():
            weighted_relationships[(from_type, to_type)] += count * 0.3
        
        # Convert to probabilities
        sequence_priors = {}
        
        for (from_type, to_type), count in weighted_relationships.items():
            # Total outgoing from this type
            total_from = sum(c for (f, t), c in weighted_relationships.items() if f == from_type)
            
            if total_from > 0:
                prob = count / total_from
                sequence_priors[(from_type, to_type)] = prob

        return sequence_priors

    def save_priors(self, output_path: str) -> bool:
        """Save priors to JSON"""
        # Convert tuple keys to string format for JSON
        void_dict = {f"{k[0]}|{k[1]}": v for k, v in self.void_relationships.items()}
        connection_dict = {f"{k[0]}|{k[1]}": v for k, v in self.connection_relationships.items()}
        geometric_dict = {f"{k[0]}|{k[1]}": v for k, v in self.geometric_connections.items()}
        spatial_dict = {f"{k[0]}|{k[1]}": v for k, v in self.spatial_containment.items()}
        
        priors_dict = {
            'sequence_priors': {
                f"{from_type}|{to_type}": prob
                for (from_type, to_type), prob in self.get_sequence_priors().items()
            },
            'relationship_counts': {
                'void': void_dict,
                'connection': connection_dict,
                'geometric': geometric_dict,
                'spatial': spatial_dict
            },
            'metadata': {
                'files_processed': self.files_processed,
                'relationships_extracted': self.relationships_extracted,
                'element_types': list(self.element_types)
            }
        }
        
        try:
            with open(output_path, 'w') as f:
                json.dump(priors_dict, f, indent=2)
            print(f"✓ Semantic priors saved: {output_path}\n")
            return True
        except Exception as e:
            print(f"✗ Failed to save: {e}")
            return False

    @staticmethod
    def load_priors(json_path: str) -> Optional[Dict]:
        """Load priors from JSON"""
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            sequence_priors = {
                tuple(k.split('|')): v
                for k, v in data['sequence_priors'].items()
            }
            
            return {
                'sequence_priors': sequence_priors,
                'relationship_counts': data.get('relationship_counts', {}),
                'metadata': data['metadata']
            }
        except Exception:
            return None


# ============================================================================
# BAYESIAN INFERENCER 
# ============================================================================

class SequenceBayesianInferencer:
    """Bayesian sequence inference"""
    
    def __init__(self, type_names: List[str], sequence_priors: Dict, default_prior: float = 0.05):
        self.type_names = type_names
        self.sequence_priors = sequence_priors
        self.default_prior = default_prior

    def infer(self, gnn_probs: np.ndarray, prev_element_type: Optional[str] = None) -> Dict:
        """Run Bayesian inference"""
        gnn_probs = np.array(gnn_probs, dtype=float)
        
        gnn_dict = {
            self.type_names[i]: float(gnn_probs[i])
            for i in range(len(self.type_names))
        }
        
        # Get priors based on previous element
        if prev_element_type is not None:
            prior_dict = {}
            prior_values = []
            
            for type_name in self.type_names:
                prob = self.sequence_priors.get((prev_element_type, type_name), self.default_prior)
                prior_dict[type_name] = prob
                prior_values.append(prob)
            
            # Normalize
            prior_sum = sum(prior_values)
            if prior_sum > 0:
                prior_dict = {k: v / prior_sum for k, v in prior_dict.items()}
        else:
            # Uniform prior
            prior_dict = {
                type_name: 1.0 / len(self.type_names)
                for type_name in self.type_names
            }
        
        # Bayesian update: posterior ∝ likelihood × prior
        posterior_dict = {}
        posterior_values = []
        
        for type_name in self.type_names:
            likelihood = gnn_dict[type_name]
            prior = prior_dict[type_name]
            posterior = likelihood * prior
            posterior_dict[type_name] = posterior
            posterior_values.append(posterior)
        
        # Normalize
        posterior_sum = sum(posterior_values)
        if posterior_sum > 0:
            posterior_dict = {k: v / posterior_sum for k, v in posterior_dict.items()}
        else:
            posterior_dict = gnn_dict.copy()
        
        # Get prediction
        pred_type = max(posterior_dict, key=posterior_dict.get)
        gnn_conf = gnn_dict[pred_type]
        posterior_conf = posterior_dict[pred_type]
        confidence_change = posterior_conf - gnn_conf

        # Recommendation
        if posterior_conf > 0.75:
            recommendation = "ACCEPT"
        elif posterior_conf > 0.50:
            recommendation = "REVIEW"
        else:
            recommendation = "EXPLORE"

        return {
            'predicted_type': pred_type,
            'gnn_confidence': float(gnn_conf),
            'posterior_confidence': float(posterior_conf),
            'confidence_change': float(confidence_change),
            'gnn_probs': gnn_dict,
            'posterior_probs': posterior_dict,
            'prior_probs': prior_dict,
            'recommendation': recommendation,
            'prev_element': prev_element_type
        }


# ============================================================================
# HELPER: Find previous element via semantic relationships
# ============================================================================

def get_previous_element_semantic(
    missing_idx: int,
    elements: List,
    graph: nx.Graph,
    ifc_file
) -> Optional[str]:

    missing_elem = elements[missing_idx]
    
    # Try to find void relationship (e.g., this is a door in a wall)
    try:
        for rel in ifc_file.by_type("IfcRelFillsElement"):
            if rel.RelatedBuildingElement == missing_elem:
                opening = rel.RelatingOpeningElement
                # Find what this opening voids
                for void_rel in ifc_file.by_type("IfcRelVoidsElement"):
                    if void_rel.RelatedOpeningElement == opening:
                        wall = void_rel.RelatingBuildingElement
                        if wall:
                            return normalize_element_type(wall.is_a())
    except:
        pass
    
    # Try connection relationships
    try:
        for rel in ifc_file.by_type("IfcRelConnectsElements"):
            related = getattr(rel, "RelatedElement", None) or getattr(rel, "RelatedElements", None)
            related_list = related if isinstance(related, (list, tuple)) else ([related] if related is not None else [])
            
            if missing_elem in related_list:
                relating = getattr(rel, "RelatingElement", None)
                if relating:
                    return normalize_element_type(relating.is_a())
    except:
        pass
    
    # Fallback: use graph neighbors
    neighbors = list(graph.neighbors(missing_idx))
    if neighbors:
        prev_idx = min(neighbors)
        return normalize_element_type(elements[prev_idx].is_a())
    
    return None


# ============================================================================
# MAIN PIPELINE
# ============================================================================

class Level1SemanticPipeline:
    """Complete pipeline: GNN + Semantic Bayesian"""
    
    def __init__(
        self,
        model_path: str,
        model_dims: Dict,
        library_dir: str,
        element_types: Tuple[str, ...],
        device: str = "cpu"
    ):
        self.model_path = model_path
        self.model_dims = model_dims
        self.library_dir = library_dir
        self.element_types = element_types
        self.device = device
        
        self.model = None
        self.inferencer = None
        self.priors = None
        self.type_map = {elem: i for i, elem in enumerate(element_types)}
        self.reverse_type_map = {i: elem for i, elem in enumerate(element_types)}

    def setup(self, force_rebuild_priors: bool = False) -> bool:
        """Setup: Load model and semantic priors"""
        print("\n" + "="*80)
        print("LEVEL 1: GNN + SEMANTIC BAYESIAN - SETUP")
        print("="*80)
        
        # Load GNN model
        print(f"\n[Loading GNN model from {self.model_path}]")
        try:
            self.model = MissingElementGNN.load(
                self.model_path,
                self.model_dims['in'],
                self.model_dims['hidden'],
                self.model_dims['out_type'],
                self.model_dims['out_geom']
            )
            self.model.to(self.device)
            self.model.eval()
            print("✓ Model loaded\n")
        except Exception as e:
            print(f"✗ Failed to load model: {e}")
            return False

        # Load or build semantic priors
        print(f"[Loading/building SEMANTIC priors from {self.library_dir}]")
        priors_path = "semantic_sequence_priors.json"
        
        if not force_rebuild_priors and os.path.exists(priors_path):
            print(f"Loading cached priors...")
            self.priors = SemanticSequenceLibraryBuilder.load_priors(priors_path)
            if self.priors:
                print("✓ Priors loaded from cache\n")
                self._display_priors()
            else:
                print("Cache load failed, rebuilding...\n")
                if not self._build_priors():
                    return False
        else:
            print("Building priors from library...")
            if not self._build_priors():
                return False

        # Initialize inferencer
        gnn_types = getattr(self, 'gnn_element_types', self.element_types)
        self.inferencer = SequenceBayesianInferencer(
            type_names=list(gnn_types),  
            sequence_priors=self.priors['sequence_priors']  
        )
        
        print("✓ Setup complete\n")
        return True

    def _build_priors(self) -> bool:
        """Build semantic priors from library"""
        builder = SemanticSequenceLibraryBuilder(self.element_types)
        
        if not builder.build_from_library(self.library_dir):
            return False
        
        if not builder.save_priors("semantic_sequence_priors.json"):
            return False
        
        self.priors = SemanticSequenceLibraryBuilder.load_priors("semantic_sequence_priors.json")
        self._display_priors()
        return self.priors is not None
    
    def _display_priors(self):
        """Display loaded priors"""
        print("\n" + "="*80)
        print("SEMANTIC SEQUENCE PRIORS")
        print("="*80)
        print("\nThese probabilities represent: P(next_element | previous_element)")
        print("Based on semantic relationships extracted from IFC library")
        print("\n" + "-"*80)
        
        priors = self.priors['sequence_priors']
        
        # Group by source element type
        by_source = defaultdict(list)
        for (prev, next_elem), prob in priors.items():
            by_source[prev].append((next_elem, prob))
        
        # Display grouped by source
        for source_type in sorted(by_source.keys()):
            print(f"\nWhen previous element is {source_type}:")
            transitions = sorted(by_source[source_type], key=lambda x: x[1], reverse=True)
            for next_type, prob in transitions:
                bar = "█" * int(prob * 50)  # Visual bar
                print(f"  → {next_type:15} {prob:6.1%} {bar}")
        
        print("\n" + "="*80 + "\n")

    def run_inference(
        self,
        ifc_path: str,
        prev_element_type: Optional[str] = None,
        auto_detect_prev: bool = True,
        target_element_type: Optional[str] = None  # User can specify target
    ) -> Optional[Dict]:

        print("\n" + "="*80)
        print("LEVEL 1: SEMANTIC INFERENCE")
        print("="*80)

        
        if target_element_type:
            print(f"→ User specified target: {target_element_type}")
        
        # Load IFC
        print("\n[Step 1: Loading IFC]")
        try:
            data, elements = build_graph(ifc_path, classes=self.element_types)
            ifc_file = ifcopenshell.open(ifc_path)
            print(f"✓ Loaded {len(elements)} elements")
        except Exception as e:
            print(f"✗ Failed to load IFC: {e}")
            return None

        # Detect missing element
        print("\n[Step 2: Anomaly detection]")
        try:
            with torch.no_grad():
                embeddings = self.model(data.x.to(self.device), data.edge_index.to(self.device))
            
            nbr = NearestNeighbors(n_neighbors=4)
            nbr.fit(embeddings.cpu().numpy())
            distances, _ = nbr.kneighbors(embeddings.cpu().numpy())
            anomaly_score = distances.mean(axis=1)
            
            missing_idx = anomaly_score.argmax()
            print(f"✓ Missing element at index {missing_idx}")
        except Exception as e:
            print(f"✗ Anomaly detection failed: {e}")
            return None

        # GNN prediction
        print("\n[Step 3: GNN prediction]")
        try:
            gap_embedding = embeddings[missing_idx:missing_idx+1]
            
            with torch.no_grad():
                type_logits = self.model.predict_type(gap_embedding)
                gnn_probs = torch.softmax(type_logits, dim=1)[0].cpu().numpy()
                geom_pred = self.model.predict_geometry(gap_embedding)[0].cpu().numpy()
            
            gnn_pred_idx = np.argmax(gnn_probs)
            gnn_pred_type = self.reverse_type_map[gnn_pred_idx]
            gnn_confidence = gnn_probs[gnn_pred_idx]
            
            print(f"✓ GNN: {gnn_pred_type} ({gnn_confidence:.1%})")
        except Exception as e:
            print(f"✗ GNN prediction failed: {e}")
            return None

        # Auto-detect semantic context
        detected_prev = None
        if auto_detect_prev and prev_element_type is None:
            detected_prev = get_previous_element_semantic(
                missing_idx, elements, data._graph, ifc_file
            )
            if detected_prev:
                print(f"✓ Auto-detected context: {detected_prev} (via semantic relationships)")
                prev_element_type = detected_prev

        # Bayesian update
        print("\n[Step 4: Semantic Bayesian update]")
        
        # Check if we have priors for this context
        if prev_element_type:
            gnn_types = getattr(self, 'gnn_element_types', self.element_types)
            has_priors = any(
                (prev_element_type, target) in self.priors['sequence_priors']
                for target in gnn_types
            )
            if not has_priors:
                print(f" Warning: No semantic priors found for context '{prev_element_type}'")
                print(f"   The library has no relationships starting from {prev_element_type}")
                print(f"   → Falling back to uniform prior (no Bayesian update)")
                prev_element_type = None
        
        bayesian_result = self.inferencer.infer(gnn_probs, prev_element_type=prev_element_type)
        
        # Display results based on whether user specified a target
        if target_element_type:
            gnn_types = getattr(self, 'gnn_element_types', self.element_types)
            if target_element_type in gnn_types:
                target_idx = list(gnn_types).index(target_element_type)
                target_gnn_prob = gnn_probs[target_idx]
                target_posterior_prob = bayesian_result['posterior_probs'][target_element_type]
                
                print(f"✓ Bayesian complete")
                print(f"  User target: {target_element_type}")
                print(f"  GNN confidence:       {target_gnn_prob:.1%}")
                print(f"  Posterior confidence: {target_posterior_prob:.1%}")
                print(f"  Change:               {target_posterior_prob - target_gnn_prob:+.1%}")
                
                if prev_element_type:
                    print(f"  Context used: {prev_element_type}")
                else:
                    print(f"  Context: None (uniform prior)")
            else:
                print(f"⚠  Target '{target_element_type}' not in GNN types")
                print(f"   GNN was trained on: {list(gnn_types)}")
                print(f"   → Falling back to top GNN prediction")
        else:
            # Standard output
            print(f"✓ Bayesian complete")
            if prev_element_type:
                print(f"  Context: {prev_element_type}")
                print(f"  GNN → Posterior: {bayesian_result['gnn_confidence']:.1%} → {bayesian_result['posterior_confidence']:.1%} ({bayesian_result['confidence_change']:+.1%})")
            else:
                print(f"  No context (uniform prior)")
            print(f"  Recommendation: {bayesian_result['recommendation']}")

        result = {
            'missing_element_idx': missing_idx,
            'prev_element_type': prev_element_type,
            'target_element_type': target_element_type,
            'gnn_prediction': {
                'type': gnn_pred_type,
                'confidence': gnn_confidence,
                'probs': gnn_probs.tolist(),
                'centroid': geom_pred[:3].tolist(),
                'bbox': geom_pred[3:].tolist()
            },
            'bayesian_result': bayesian_result,
            'final_recommendation': bayesian_result['recommendation']
        }

        return result

    def display_result(self, result: Dict):
        """Display results"""
        print("\n" + "="*80)
        print("RESULTS SUMMARY")
        print("="*80)
        
        print(f"\nPredicted Type: {result['bayesian_result']['predicted_type']}")
        print(f"Recommendation: {result['final_recommendation']}")
        
        if result['prev_element_type']:
            print(f"\n✓ Semantic Context:")
            print(f"  Previous: {result['prev_element_type']}")
            print(f"  GNN:       {result['bayesian_result']['gnn_confidence']:.1%}")
            print(f"  Posterior: {result['bayesian_result']['posterior_confidence']:.1%}")
            print(f"  Change:    {result['bayesian_result']['confidence_change']:+.1%}")
        else:
            print(f"\n✗ No context")
        
        print(f"\nType Probabilities:")
        print(f"{'Type':<15} {'GNN':<12} {'Prior':<12} {'Posterior':<12}")
        print("-" * 52)
        
        for type_name in result['bayesian_result']['gnn_probs'].keys():
            gnn_p = result['bayesian_result']['gnn_probs'][type_name]
            prior_p = result['bayesian_result']['prior_probs'][type_name]
            post_p = result['bayesian_result']['posterior_probs'][type_name]
            marker = "→ " if type_name == result['bayesian_result']['predicted_type'] else "  "
            print(f"{marker}{type_name:<13} {gnn_p:<12.1%} {prior_p:<12.1%} {post_p:<12.1%}")
        
        print("\n" + "="*80 + "\n")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    
    MODEL_PATH = r"path\trained_missing_element_model.pt"  
    LIBRARY_DIR = r"path\lib"               
    TEST_IFC = r"path\ifc_test_model.ifc"               
    
 
    MODEL_DIMS = {
        'in': 10,
        'hidden': 64,
        'out_type': 5,  # Matches your trained model
        'out_geom': 9
    }
    
    # NOTE: IfcBeam and IfcColumn ARE included in library extraction
    # This gives you semantic priors for ALL element types
    # But GNN predictions are limited to these 5 types
    ELEMENT_TYPES = ("IfcWall", "IfcSlab", "IfcColumn", "IfcBeam", "IfcDoor", "IfcWindow")
    
    
    GNN_ELEMENT_TYPES = ("IfcWall", "IfcSlab", "IfcColumn", "IfcDoor", "IfcWindow")
    
    # Setup
    pipeline = Level1SemanticPipeline(
        model_path=MODEL_PATH,
        model_dims=MODEL_DIMS,
        library_dir=LIBRARY_DIR,
        element_types=ELEMENT_TYPES,  
        device="cpu"
    )
    
    # Override for GNN inference 
    pipeline.gnn_element_types = GNN_ELEMENT_TYPES
    
    print("\n" + "="*80)
    print("CONFIGURATION")
    print("="*80)
    print(f"\nLibrary element types (for semantic extraction):")
    for elem in ELEMENT_TYPES:
        print(f"  • {elem}")
    print(f"\nGNN element types (for predictions):")
    for elem in GNN_ELEMENT_TYPES:
        print(f"  • {elem}")
    print("\n" + "="*80)
    
    if not pipeline.setup(force_rebuild_priors=True):
        print(" Setup failed")
        exit(1)
    
    # Run inference
    print("\n[INFERENCE: Auto-detect context]")
    result = pipeline.run_inference(TEST_IFC, auto_detect_prev=True)
    
 
    
    print("\n" + "="*80)
    print("✓ Semantic pipeline complete!")
    print("="*80 + "\n")
