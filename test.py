import pandas as pd

df = pd.read_csv("client_payments_100_rows.csv")
def client(client_id: str):
    client_data=[]
    for index, row in df.iterrows():
        if row['client_id'] == client_id:
            client_data.append(row)
    if not client_data:
        return None

    output_df = pd.DataFrame(client_data)
    output_file = f"clients/{client_id}.csv"
    output_df.to_csv(output_file, index=False)
    return output_file
client("C007")
