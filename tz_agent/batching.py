"""Bounded batches by count AND characters; no silent prefix truncation."""
def batches(items, size=25, max_chars=10000, text=lambda x:x.text):
    batch=[]; chars=0
    for item in items:
        length=len(text(item))
        if batch and (len(batch)>=size or chars+length>max_chars):
            yield batch;batch=[];chars=0
        batch.append(item);chars+=length
    if batch:yield batch
