import "./globals.css";

export const metadata = {
  title: "Japanese telco intent classification — small model vs LLM",
  description: "TF-IDF, fine-tuned Japanese BERT and few-shot LLMs compared on accuracy, cost and latency.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
