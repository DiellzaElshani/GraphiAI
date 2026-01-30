import json, base64, urllib.request
import Rhino
import scriptcontext as sc

# ---------------- Neo4j HTTP ----------------
def neo4j_post(tx_url, user, pwd, cypher, params=None):
    if params is None:
        params = {}
    payload = {"statements": [{"statement": cypher, "parameters": params}]}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(tx_url, data=data, method="POST")
    auth = base64.b64encode((user + ":" + pwd).encode("utf-8")).decode("utf-8")
    req.add_header("Authorization", "Basic " + auth)
    req.add_header("Content-Type", "application/json")
    resp = urllib.request.urlopen(req).read().decode("utf-8")
    return json.loads(resp)

def rows(resp):
    if resp.get("errors"):
        raise Exception(resp["errors"][0].get("message", "Neo4j error"))
    data = resp["results"][0].get("data", [])
    return [d["row"] for d in data]

# ---------------- Helpers ----------------
def norm_material_token(m):
    if m is None:
        return None
    m = str(m).strip().lower()
    if not m:
        return None
    m = m.replace(" ", "_")
    if not m.startswith("material_"):
        m = "material_" + m
    return m

def safe_float(x):
    try:
        if x is None:
            return None
        return float(x)
    except:
        return None

def bbox_volume(geom):
    try:
        bb = geom.GetBoundingBox(True)
        if not bb.IsValid: 
            return None
        dx = max(0.0, bb.Max.X - bb.Min.X)
        dy = max(0.0, bb.Max.Y - bb.Min.Y)
        dz = max(0.0, bb.Max.Z - bb.Min.Z)
        v = dx * dy * dz
        return v
    except:
        return None

def compute_volume_from_rhino(geom, tol=None):
    """
    Returns volume (float) for common Rhino geometry types.
    Falls back to bbox volume if solid volume can't be computed.
    """
    if geom is None:
        return None

    # If user already fed a number, accept it
    v = safe_float(geom)
    if v is not None:
        return v

    if tol is None:
        tol = sc.doc.ModelAbsoluteTolerance if sc.doc else 1e-6

    # Brep
    if isinstance(geom, Rhino.Geometry.Brep):
        try:
            if not geom.IsSolid:
                # still attempt, but solids are most reliable
                pass
            mp = Rhino.Geometry.VolumeMassProperties.Compute(geom)
            if mp and mp.Volume is not None:
                return float(mp.Volume)
        except:
            pass
        return bbox_volume(geom)

    # Extrusion -> Brep
    if isinstance(geom, Rhino.Geometry.Extrusion):
        try:
            b = geom.ToBrep(True)
            mp = Rhino.Geometry.VolumeMassProperties.Compute(b)
            if mp and mp.Volume is not None:
                return float(mp.Volume)
        except:
            pass
        return bbox_volume(geom)

    # Mesh
    if isinstance(geom, Rhino.Geometry.Mesh):
        try:
            if geom.IsClosed:
                mp = Rhino.Geometry.VolumeMassProperties.Compute(geom)
                if mp and mp.Volume is not None:
                    return float(mp.Volume)
        except:
            pass
        return bbox_volume(geom)

    # Generic GeometryBase: try bbox
    if isinstance(geom, Rhino.Geometry.GeometryBase):
        return bbox_volume(geom)

    return None

# ---------------- Main ----------------
matches = []
log = []

try:
    PID = (project_id or "").strip() if 'project_id' in globals() else ""
    IFC_TYPE = (IfcType or "").strip() if 'IfcType' in globals() else ""
    MAT_TOKEN = norm_material_token(material if 'material' in globals() else None)

    # Compute volume from Rhino geometry input (IfcGeometry)
    GEO_VAL = compute_volume_from_rhino(IfcGeometry if 'IfcGeometry' in globals() else None)

    # defaults
    K = int(k) if ('k' in globals() and k is not None) else 25
    K = max(1, K)
    MIN = float(minScore) if ('minScore' in globals() and minScore is not None) else 0.05
    WS = float(w_semantic) if ('w_semantic' in globals() and w_semantic is not None) else 0.6
    WG = float(w_geometric) if ('w_geometric' in globals() and w_geometric is not None) else 0.4
    CLEAN = bool(cleanup) if ('cleanup' in globals() and cleanup is not None) else True

    if not IFC_TYPE:
        raise Exception("IfcType is required (e.g. 'IfcBeam').")

    # Neo4j tx URL
    tx_url = neo4j_url.rstrip("/") + "/db/" + database.strip() + "/tx/commit"

    # Signature text must include material token as a standalone token
    parts = [IFC_TYPE, "beam"]
    if MAT_TOKEN:
        parts.append(MAT_TOKEN)
    q_text = " ".join(parts)

    # Unique query URI (include material so multiple query nodes don't collide if cleanup off)
    q_uri = "https://neo4j.local/{}/query/gh/{}".format(PID if PID else "incoming", MAT_TOKEN or "nomat")

    log.append("tx_url={}".format(tx_url))
    log.append("project_id={}".format(PID))
    log.append("IfcType={}".format(IFC_TYPE))
    log.append("material token={}".format(MAT_TOKEN))
    log.append("computed volume (qVolumeAvg)={}".format(GEO_VAL))
    log.append("q_uri={}".format(q_uri))
    log.append("q_text={}".format(q_text))
    log.append("K={}, MIN={}, WS={}, WG={}, cleanup={}".format(K, MIN, WS, WG, CLEAN))

    # Upsert query ContextSignature (store computed volume)
    cy_upsert = """
    MERGE (q:ContextSignature {elementUri:$quri})
    SET q.projectId = $pid,
        q.elementType = $etype,
        q.text = $text,
        q.materials = $mats,
        q.qVolumeAvg = $geo
    RETURN q.elementUri;
    """
    mats_list = []
    if material is not None and str(material).strip():
        mats_list = [str(material).strip()]

    _ = rows(neo4j_post(tx_url, neo4j_user, neo4j_pass, cy_upsert,
                        {"quri": q_uri, "pid": PID, "etype": IFC_TYPE, "text": q_text,
                         "mats": mats_list, "geo": GEO_VAL}))

    # Similarity query (volume-based geometry score)
    cy_sim = """
    MATCH (q:ContextSignature)
    WHERE q.elementUri = $quri
    WITH q,
         [t IN split(toLower(q.text), " ") WHERE size(trim(t)) > 2] AS qTok
    MATCH (cs:ContextSignature)
    WHERE cs.elementType = q.elementType
      AND cs.text IS NOT NULL
      AND cs.elementUri <> q.elementUri
    WITH q, cs, qTok,
         [t IN split(toLower(cs.text), " ") WHERE size(trim(t)) > 2] AS cTok
    WITH q, cs,
         (CASE
            WHEN size(qTok) + size(cTok) - size([x IN qTok WHERE x IN cTok]) = 0 THEN 0.0
            ELSE (1.0 * size([x IN qTok WHERE x IN cTok])) / (size(qTok) + size(cTok) - size([x IN qTok WHERE x IN cTok]))
          END) AS textScore,
         (CASE
            WHEN cs.qVolumeAvg IS NULL OR q.qVolumeAvg IS NULL THEN 0.0
            ELSE (1.0 / (1.0 + abs(cs.qVolumeAvg - q.qVolumeAvg)))
          END) AS geoScore
    WITH q, cs, ($w_semantic * textScore + $w_geometric * geoScore) AS score, textScore, geoScore
    WHERE score >= $minScore
    RETURN score, textScore, geoScore, q.qVolumeAvg, cs.qVolumeAvg, cs.projectId, cs.elementUri
    ORDER BY score DESC
    LIMIT $k;
    """
    res = rows(neo4j_post(tx_url, neo4j_user, neo4j_pass, cy_sim,
                          {"quri": q_uri, "w_semantic": WS, "w_geometric": WG,
                           "minScore": MIN, "k": K}))

    pretty = []
    for row in res:
        score, textScore, geoScore, qVol, csVol, pid2, euri2 = row
        pretty.append(
            "score={:.3f} sem={:.3f} geo={:.3f} | qVol={} csVol={} | {} | {}".format(
                float(score), float(textScore), float(geoScore),
                qVol, csVol, pid2, euri2
            )
        )
    matches = pretty
    log.append("matches returned: {}".format(len(matches)))
    if matches:
        log.append("top match: {}".format(matches[0]))

    # Cleanup temp query node
    if CLEAN:
        cy_del = "MATCH (q:ContextSignature {elementUri:$quri}) DETACH DELETE q;"
        neo4j_post(tx_url, neo4j_user, neo4j_pass, cy_del, {"quri": q_uri})
        log.append("cleanup: deleted temp ContextSignature ✅")

    out = "\n".join(log)

except Exception as e:
    out = "\n".join(log + ["EXCEPTION: {}".format(e)])
    matches = []
