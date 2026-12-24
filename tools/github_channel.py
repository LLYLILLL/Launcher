"""공개 릴리스 전용. 인증, 저장소 쓰기 또는 로그인 절차가 없다."""
from urllib.request import Request,urlopen
from urllib.parse import urlparse
import json
import re

CHANNEL = 'LLYLILLL/Launcher'


class ChannelError(Exception):
    pass


def get(url):
    try:
        req=Request(url,headers={'User-Agent':'Portable-Launcher','Accept':'application/vnd.github+json'})
        r=urlopen(req,timeout=60)
        u=urlparse(r.url)
        if u.scheme!='https' or not u.hostname or not (u.hostname in ('api.github.com','github.com')
                                                      or u.hostname.endswith('.githubusercontent.com')):
            r.close()
            raise ChannelError('배포 주소를 확인하십시오.')
        return r
    except OSError:
        raise ChannelError('업데이트 서버에 연결할 수 없습니다. 기존 버전으로 게임을 시작할 수 있습니다.') from None


def latest():
    with get('https://api.github.com/repos/'+CHANNEL+'/releases/latest') as r:
        data=json.loads(r.read(1_000_000))
    tag=re.fullmatch(r'render-([1-9][0-9]{0,11})',data['tag_name'])
    if not tag or data['draft'] or data['prerelease']:
        raise ChannelError('호환되는 정식 배포판이 없습니다.')
    return int(tag[1])


def package(build,renderer=False):
    tag=f'render-{build}'
    file=f'renderer-{build}.zip' if renderer else f'{build}.d2kup'
    return get(f'https://github.com/{CHANNEL}/releases/download/{tag}/{file}')
