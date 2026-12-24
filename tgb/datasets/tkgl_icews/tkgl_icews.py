import csv
import datetime
import glob, os


CAMEO_TYPO_MAP = {
    "13y": "137",  # "Threaten with repression" (corrupted code in 2017 ICEWS)
}


def normalize_cameo_code(code: str) -> str:
    r"""
    Normalize a raw CAMEO event code string so zero-padded ("042", "0841", "010")
    and unpadded ("42", "841", "10") codes map to the same canonical key, and
    known corrupted codes (e.g. "13y" -> "137") are merged.
    """
    code = str(code).strip()
    code = CAMEO_TYPO_MAP.get(code, code)
    return code.lstrip("0") or "0"


def load_csv_raw(fname):
    r"""
    load from the raw data and retrieve, timestamp, head, tail, relation 
    convert all dates into unix timestamps
    #! Event ID	Event Date	Source Name	Source Sectors	Source Country	Event Text	CAMEO Code	Intensity	Target Name	Target Sectors	Target Country	Story ID	Sentence Number	Publisher	City	District	Province	Country	Latitude	Longitude
    """
    out_dict = {}
    first_row = True
    num_lines = 0
    with open(fname, 'r', encoding='ISO-8859-1') as f:
        reader = csv.reader(f, delimiter ='\t')
        for row in reader: 
            if first_row:
                first_row = False
                continue
            date = row[1] #1995-01-01
            head = row[2]
            tail = row[8]
            relation_type = normalize_cameo_code(row[6]) #CAMEO code (normalized)
            if (len(date) == 0):
                continue
            
            if ("None" in date or "None" in head or "None" in tail or "None" in relation_type):
                continue
            else:
                 #! remove redundant edges with same timestamps
                TIME_FORMAT = "%Y-%m-%d" #2018-01-01
                date_cur = datetime.datetime.strptime(date, TIME_FORMAT)
                ts = int(date_cur.timestamp())
                num_lines += 1
                if (ts in out_dict):
                    if (head, tail, relation_type) in out_dict[ts]:
                        out_dict[ts][(head, tail, relation_type)] += 1
                    else:
                        out_dict[ts][(head, tail, relation_type)] = 1
                else:
                    out_dict[ts] = {}
                    out_dict[ts][(head, tail, relation_type)] = 1
    return out_dict, num_lines


def write2csv(outname, out_dict):

    node_dict = {}
    max_node_id = 0
    edge_type_dict = {}
    max_edge_type_id = 0

    with open(outname, 'w') as f:
        writer = csv.writer(f, delimiter =',')
        writer.writerow(['date', 'head', 'tail', 'relation_type'])

        for date in out_dict:
            for edge in out_dict[date]:
                head = edge[0]
                tail = edge[1]
                relation_type = edge[2]
                if head not in node_dict:
                    node_dict[head] = max_node_id
                    max_node_id += 1
                if tail not in node_dict:
                    node_dict[tail] = max_node_id
                    max_node_id += 1
                if relation_type not in edge_type_dict:
                    edge_type_dict[relation_type] = max_edge_type_id
                    max_edge_type_id += 1
                row = [date, node_dict[head], node_dict[tail], edge_type_dict[relation_type]]
                writer.writerow(row)
    return node_dict, edge_type_dict


def writeEdgeTypeMapping(edge_type_dict, outname):
    r"""
    write the edge type mapping to a file
    """
    with open(outname, 'w') as f:
        writer = csv.writer(f, delimiter =',')
        writer.writerow(['edge_id', 'type'])
        for key in edge_type_dict:
            writer.writerow([key, edge_type_dict[key]])




def remap_v1_to_v2(
    v1_edgelist: str,
    v1_edgemapping: str,
    out_edgelist: str,
    out_edgemapping: str,
):
    r"""
    Remap a v1 tkgl-icews edgelist and edgemapping to v2 by normalizing CAMEO
    codes (merging zero-padded/unpadded pairs and '13y' -> '137') and
    deduplicating any (date, head, tail, relation_type) quadruples.
    """
    old_id_to_new_id = {}
    canonical_to_new_id = {}

    with open(v1_edgemapping, "r") as f:
        reader = csv.reader(f)
        next(reader, None)  # header: edge_id,type (raw_code, int_id)
        for row in reader:
            if not row:
                continue
            raw_code, old_id_str = row[0], row[1]
            norm_code = normalize_cameo_code(raw_code)
            if norm_code not in canonical_to_new_id:
                canonical_to_new_id[norm_code] = len(canonical_to_new_id)
            old_id_to_new_id[int(old_id_str)] = canonical_to_new_id[norm_code]

    writeEdgeTypeMapping(canonical_to_new_id, out_edgemapping)

    seen_per_ts = {}
    with open(v1_edgelist, "r") as fin, open(out_edgelist, "w", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        header = next(reader, None)
        if header:
            writer.writerow(header)
        for row in reader:
            if not row:
                continue
            ts = row[0]
            head = row[1]
            tail = row[2]
            new_rel = old_id_to_new_id[int(row[3])]
            key = (head, tail, new_rel)
            if ts not in seen_per_ts:
                seen_per_ts = {ts: {key}}
                writer.writerow([ts, head, tail, new_rel])
            elif key not in seen_per_ts[ts]:
                seen_per_ts[ts].add(key)
                writer.writerow([ts, head, tail, new_rel])

    return canonical_to_new_id, old_id_to_new_id


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Build or remap tkgl-icews v2 with normalized CAMEO relation codes."
    )
    parser.add_argument("--v1-edgelist", type=str, default=None, help="Path to v1 tkgl-icews_edgelist.csv")
    parser.add_argument("--v1-edgemapping", type=str, default=None, help="Path to v1 tkgl-icews_edgemapping.csv")
    parser.add_argument("--out-edgelist", type=str, default="tkgl-icews_edgelist_v2.csv")
    parser.add_argument("--out-edgemapping", type=str, default="tkgl-icews_edgemapping_v2.csv")
    args = parser.parse_args()

    if args.v1_edgelist and args.v1_edgemapping:
        canonical_map, _ = remap_v1_to_v2(
            args.v1_edgelist,
            args.v1_edgemapping,
            args.out_edgelist,
            args.out_edgemapping,
        )
        print(f"Remapped tkgl-icews v1 -> v2: {len(canonical_map)} unique normalized relations")
        return

    total_lines = 0
    total_edge_dict = {} 
    #1. find all files with .txt in the folder
    for file in glob.glob("*.tab"):
        print ("processing", file)
        edge_dict, num_lines = load_csv_raw(file)
        total_lines += num_lines
        print ("-----------------------------------")
        print ("file, ", file)
        print ("number of lines, ", num_lines)
        print ("number of days, ", len(edge_dict))
        print ("-----------------------------------")
        total_edge_dict.update(edge_dict)
    print ("total number of lines", total_lines)
    print ("total number of days", len(total_edge_dict))    
    node_dict, edge_type_dict = write2csv(args.out_edgelist, total_edge_dict)
    writeEdgeTypeMapping(edge_type_dict, args.out_edgemapping)




if __name__ == "__main__":
    main()