"""Read-only zarr store over HTTP that never mistakes a network fault for missing data: only 404 means 'no such chunk'."""
import collections.abc, threading, time


class Http(collections.abc.MutableMapping):
    def __init__(s, url):
        s.url, s.here = url.rstrip('/'), threading.local()

    def __getstate__(s):
        return s.url

    def __setstate__(s, url):
        s.__init__(url)

    def __getitem__(s, k):
        import requests

        for t in range(9):
            try:
                if not hasattr(s.here, 's'):
                    s.here.s = requests.Session()
                r = s.here.s.get(f'{s.url}/{k}', timeout=60)
                if r.status_code == 404:
                    raise KeyError(k)
                if r.status_code == 200 and len(r.content) == int(r.headers.get('content-length', len(r.content))):
                    return r.content
                why = r.status_code
            except requests.RequestException as e:
                why = repr(e)
                del s.here.s
            time.sleep(min(2**t, 30))
        raise OSError(f'{s.url}/{k}: {why}')

    def __contains__(s, k):
        try:
            s[k]
            return True
        except KeyError:
            return False

    def _no(s, *a):
        raise TypeError('read only')

    __setitem__ = __delitem__ = _no

    def __iter__(s):
        return iter(())

    def __len__(s):
        return 0
