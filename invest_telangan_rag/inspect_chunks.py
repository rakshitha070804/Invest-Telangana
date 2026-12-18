import pickle

with open("vectorstore/chunks.pkl", "rb") as f:
    documents = pickle.load(f)

for i, doc in enumerate(documents, 1):

    print("\n" + "=" * 70)
    print("CHUNK:", i)
    print("PAGE:", doc.metadata.get("page", "Unknown"))
    print("=" * 70)

    print(doc.page_content)