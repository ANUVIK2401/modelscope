# ModelScope video

[Watch the demo](https://modelscope-anuvik.vercel.app/) · [Open the MP4](https://modelscope-anuvik.vercel.app/modelscope-demo.mp4)

The static player uses the adjacent poster and a separately hosted video export. Git tracks the page and poster. To preview a fresh clone or prepare a new deployment, run these commands from the repository root to restore the video if it is missing.

```bash
cd docs/demo
test -f modelscope-demo.mp4 || curl --fail --location https://modelscope-anuvik.vercel.app/modelscope-demo.mp4 --output modelscope-demo.mp4
python3 -m http.server 8080 --bind 127.0.0.1
```

Open [the local player](http://127.0.0.1:8080/) and check playback. The current export runs for 99 seconds and has embedded on-screen captions. Deploy only the player, poster and MP4 together.

The repository's MIT license covers the code. The soundtrack is “Can You Hear the Music” by Ludwig Göransson from *Oppenheimer*. Music rights belong to their respective owners.
