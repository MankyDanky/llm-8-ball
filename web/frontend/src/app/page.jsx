import Script from 'next/script';
import { gameMarkup } from './game-markup';

export default function Home() {
  return (
    <>
      <div dangerouslySetInnerHTML={{ __html: gameMarkup }} />
      <Script src="/game.js" strategy="afterInteractive" />
    </>
  );
}
