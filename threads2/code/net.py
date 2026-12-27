import urllib.request,urllib.error,time,json,re,os
from concurrent.futures import ThreadPoolExecutor
S='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
def get(u,tries=8):
    """only 403/404 means 'not there'; every other fault is retried, then raised"""
    for t in range(tries):
        try:
            r=urllib.request.urlopen(u.replace(' ','%20'),timeout=60);b=r.read();n=r.headers.get('content-length')
            if n is None or int(n)==len(b):return b
        except urllib.error.HTTPError as e:
            if e.code in(403,404):return b''
        except Exception:pass
        time.sleep(min(1.7**t,25))
    raise RuntimeError(u)
raw=lambda k:get(S+k)
def ls(p):
    r=get(S+'?list-type=2&delimiter=/&prefix='+p).decode();return re.findall('<Key>([^<]+)',r)+re.findall('<CommonPrefixes><Prefix>([^<]+)',r)
